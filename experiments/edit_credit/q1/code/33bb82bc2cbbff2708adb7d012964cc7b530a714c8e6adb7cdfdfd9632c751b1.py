import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# The reference runs the whole pipeline in float32 (fp16 Linear outputs are
# upcast to fp32 before ReLU / Softmax / Hardtanh and before the second
# Linear).  The evaluator tolerance is extremely tight (atol=1e-5,
# rtol~1.2e-4), so the GEMMs must match fp32 accuracy.  tl.dot on this NPU
# falls back to a low-precision (TF32-like) MAC and drifts ~2e-3 relatively,
# which fails.  We therefore compute each GEMM with explicit float32 FMA:
#   acc = sum_k x[m, k] * w[n, k]
# using tl.sum(x * w) (no tl.dot).  The whole model is expressed as exactly
# two Triton kernels:
#   kernel 1:  h = softmax( relu( x @ w1^T + b1 ) )     (fused ReLU+Softmax)
#   kernel 2:  out = (hardtanh(h)) @ w2^T + b2          (fused Hardtanh+GEMM)
# ---------------------------------------------------------------------------

@triton.jit
def _fc1_relu_softmax_kernel(X, W, B, H,
                             M, HIDDEN, K,
                             stride_xm, stride_xk,
                             stride_wn, stride_wk,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr,
                             BLOCK_H: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < HIDDEN

    acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(W + offs_h[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                    mask=mask_k[:, None] & mask_h[None, :], other=0.0)
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)

    b = tl.load(B + offs_h, mask=mask_h, other=0.0)
    acc += b[None, :]
    acc = tl.maximum(acc, 0.0)  # ReLU

    hmax = tl.max(acc, axis=1)
    e = tl.exp(acc - hmax[:, None])
    e = tl.where(mask_h[None, :], e, 0.0)
    denom = tl.sum(e, axis=1)
    sm = e / denom[:, None]  # Softmax(dim=1)

    tl.store(H + offs_m[:, None] * HIDDEN + offs_h[None, :], sm,
             mask=mask_m[:, None] & mask_h[None, :])


@triton.jit
def _fc2_hardtanh_kernel(H, W, B, Y,
                         M, N, K,
                         stride_hm, stride_hk,
                         stride_wn, stride_wk,
                         stride_ym, stride_yn,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                         BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        h = tl.load(H + offs_m[:, None] * stride_hm + offs_k[None, :] * stride_hk,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        h = tl.minimum(tl.maximum(h, -1.0), 1.0)  # Hardtanh
        w = tl.load(W + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.sum(h[:, :, None] * w[None, :, :], axis=1)

    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]

    tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        HIDDEN = self.fc1.out_features
        N = self.fc2.out_features
        dev = x.device

        x32 = x.to(torch.float32).contiguous()
        w1 = self.fc1.weight.to(torch.float32).contiguous()
        b1 = self.fc1.bias.to(torch.float32).contiguous()
        w2 = self.fc2.weight.to(torch.float32).contiguous()
        b2 = self.fc2.bias.to(torch.float32).contiguous()

        h = torch.empty((M, HIDDEN), device=dev, dtype=torch.float32)
        out = torch.empty((M, N), device=dev, dtype=torch.float32)

        _fc1_relu_softmax_kernel[(triton.cdiv(M, 16),)](
            x32, w1, b1, h, M, HIDDEN, K,
            x32.stride(0), x32.stride(1),
            w1.stride(0), w1.stride(1),
            BLOCK_M=16, BLOCK_N=64, BLOCK_K=32,
            BLOCK_H=triton.next_power_of_2(HIDDEN),
        )

        _fc2_hardtanh_kernel[(triton.cdiv(M, 16), triton.cdiv(N, 16))](
            h, w2, b2, out, M, N, HIDDEN,
            h.stride(0), h.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=32,
        )

        return out
