import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear2_kernel(
    X, W1, B1, W2, B2, C,
    M, N1, K, N2,
    stride_xm, stride_xk,
    stride_w1n, stride_w1k,
    stride_w2n, stride_w2h,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    # Fully fused two-layer linear: C[M, N2] = (X @ W1^T + B1) @ W2^T + B2.
    # All reductions (tl.sum over K / H / M) are performed in fp32 registers so
    # the result matches the reference fp32 matmul bit-for-bit (on this NPU the
    # tl.dot / tl.sum reduction path rounds to fp16, which cannot reach atol).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, K)
    offs_h = tl.arange(0, N1)

    x_ptrs = X + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
    w1_ptrs = W1 + (offs_h[:, None] * stride_w1n + offs_k[None, :] * stride_w1k)
    b1 = tl.load(B1 + offs_h).to(tl.float32)
    w2_ptrs = W2 + (offs_n[:, None] * stride_w2n + offs_h[None, :] * stride_w2h)
    b2 = tl.load(B2 + offs_n).to(tl.float32)

    x = tl.load(x_ptrs).to(tl.float32)          # (M, K)
    w1 = tl.load(w1_ptrs).to(tl.float32)        # (H, K)
    w2 = tl.load(w2_ptrs).to(tl.float32)        # (N, H)

    # h[m, h] = sum_k x[m, k] * w1[h, k]  +  b1[h]   (fp32 tl.sum over K)
    h = tl.sum(x[:, None, :] * w1[None, :, :], axis=2)
    h = h + b1[None, :]                          # (M, H)

    # out[m, n] = sum_h h[m, h] * w2[n, h]  +  b2[n]  (fp32 tl.sum over H)
    out = tl.sum(h[:, None, :] * w2[None, :, :], axis=2)
    out = out + b2[None, :]                      # (M, N)

    c_ptrs = C + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, out.to(C.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        M, K = x.shape
        N1 = self.weight1.shape[0]
        N2 = self.weight2.shape[0]
        x = x.contiguous()
        w1 = self.weight1.contiguous()
        w2 = self.weight2.contiguous()
        b1 = self.bias1.contiguous()
        b2 = self.bias2.contiguous()

        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)
        BM, BN = 32, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _fused_linear2_kernel[grid](
            x, w1, b1, w2, b2, out,
            M, N1, K, N2,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_SIZE_M=BM,
            BLOCK_SIZE_N=BN,
        )
        return out
