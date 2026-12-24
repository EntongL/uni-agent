import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(X, W, Bias, Out,
                                  M, N, K,
                                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Fused Linear -> ELU -> hardshrink.
    #   lin[m, n] = sum_k X[m, k] * W[n, k] + Bias[n]
    #   y = ELU(lin)  = lin if lin > 0 else expm1(lin)
    #   out = hardshrink(y) = y if |y| > 0.5 else 0.0
    # X: (M, K) row-major, W: (N, K) row-major, Bias: (N,), Out: (M, N) row-major
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        mask_k = offs_k < K
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    # GEMM epilogue: bias, then ELU, then hardshrink.
    b_bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    lin = acc + b_bias[None, :]
    y = tl.where(lin > 0.0, lin, tl.exp(lin) - 1.0)
    y = tl.where(tl.abs(y) > 0.5, y, 0.0)

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        x = x.contiguous()
        w = w.contiguous()
        b = b.contiguous()
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM, BN, BK = 64, 64, 64
        _linear_elu_hardshrink_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
