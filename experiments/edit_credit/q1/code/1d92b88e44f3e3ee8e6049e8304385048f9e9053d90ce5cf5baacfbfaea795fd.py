import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_add_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # x: [M, K] float32 row-major ; W (nn.Linear weight): [N, K] float32 row-major
    # y[m, n] = sum_k x[m, k] * W[n, k]  ==  (x_tile @ W_tile^T)[m, n]
    # Load A = x_tile [BM, BK], B = W_tile [BN, BK] and compute tl.dot(A, trans(B))
    # so that out[m, n] = sum_k A[m, k] * B[n, k]. All fp32 (matches torch.matmul).
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)              # [BM, BK] fp32
        b = tl.load(b_ptrs)              # [BN, BK] fp32
        acc = tl.dot(a, tl.trans(b), acc)  # [BM, BN] fp32 accumulate
        a_ptrs += BK
        b_ptrs += BK

    bval = tl.load(b_ptr + offs_n).to(tl.float32)   # [BN]
    acc += bval[None, :]

    # GELU (exact tanh form, float32)
    inner = 0.7978845608028654 * (acc + 0.044715 * (acc * acc * acc))
    y = acc * 0.5 * (1.0 + tl.math.tanh(inner))

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        W = self.linear.weight.contiguous()
        b = self.bias
        M, K = x.shape
        N = W.shape[0]

        out = x.new_zeros((M, N))   # real tensor on x's device, float32

        BM = 16 if M < 16 else 64
        BN = 32 if N < 32 else 64
        BK = 32 if K < 32 else 64

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_add_kernel[grid](
            x, W, b, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
