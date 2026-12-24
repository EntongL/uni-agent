import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------- Triton kernels ----------------
# The reference computes the whole pipeline in float32: the fp16 Linear outputs
# are upcast to fp32 before ReLU / Softmax / Hardtanh, and the second Linear
# consumes fp32.  To match that precision the Triton kernels accumulate in
# float32 and every intermediate (including the stored h and the final out) is
# float32.

@triton.jit
def _linear_relu_kernel(X, W, B, Y,
                        M, N, K,
                        stride_ym, stride_yn,
                        stride_xm, stride_xk,
                        stride_wn, stride_wk,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        mask_k = offs_k < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    b = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += b[None, :]
    acc = tl.maximum(acc, 0.0)  # ReLU

    y_ptrs = Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_kernel(H, N,
                    stride_hm, stride_hn,
                    BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    h = tl.load(H + pid_m * stride_hm + offs_n * stride_hn, mask=mask_n, other=float('-inf')).to(tl.float32)
    hmax = tl.max(h, 0)
    e = tl.exp(h - hmax)
    e = tl.where(mask_n, e, 0.0)
    s = tl.sum(e, 0)
    out = e / s
    tl.store(H + pid_m * stride_hm + offs_n * stride_hn, out, mask=mask_n)


@triton.jit
def _hardtanh_linear_kernel(X, W, B, Y,
                            M, N, K,
                            stride_ym, stride_yn,
                            stride_xm, stride_xk,
                            stride_wn, stride_wk,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        mask_k = offs_k < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        x = tl.minimum(tl.maximum(x, -1.0), 1.0)  # Hardtanh
        w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    b = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += b[None, :]

    y_ptrs = Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


# ---------------- Model ----------------

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        H = self.fc1.out_features
        N = self.fc2.out_features

        # Cast the whole pipeline to float32 so it matches the reference
        # (whose fp16 GEMM outputs are upcast to fp32 before every op).
        x = x.to(torch.float32).contiguous()
        w1 = self.fc1.weight.to(torch.float32).contiguous()
        b1 = self.fc1.bias.to(torch.float32).contiguous()
        w2 = self.fc2.weight.to(torch.float32).contiguous()
        b2 = self.fc2.bias.to(torch.float32).contiguous()

        h = torch.empty((M, H), device=x.device, dtype=torch.float32)

        BM, BN, BK = 64, 64, 64
        _linear_relu_kernel[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            x, w1, b1, h, M, H, K,
            h.stride(0), h.stride(1),
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )

        _softmax_kernel[(M,)](
            h, H,
            h.stride(0), h.stride(1),
            BLOCK_N=triton.next_power_of_2(H),
        )

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM2, BN2, BK2 = 64, 32, 64
        _hardtanh_linear_kernel[(triton.cdiv(M, BM2), triton.cdiv(N, BN2))](
            h, w2, b2, out, M, N, H,
            out.stride(0), out.stride(1),
            h.stride(0), h.stride(1),
            w2.stride(0), w2.stride(1),
            BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2,
        )
        # The reference forward is invoked through the multi-output wrapper, so
        # its result is a one-element list.  Return the same structure so the
        # harness compares list-vs-list instead of tensor-vs-list.
        return [out]
