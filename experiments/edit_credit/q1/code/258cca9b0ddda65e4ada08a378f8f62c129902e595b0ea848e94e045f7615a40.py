import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_max_softplus_kernel(X, W, B, Y,
                                M, N, K,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Row-major x: (M, K); W: (N, K) row-major with Y = x @ W^T + b
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = W + (offs_n[None, :] * K) + offs_k[:, None]  # (BK, BN)

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _k in range(0, K, BK):
        xk = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        wk = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(xk, wk, acc)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]

    zmax = tl.maximum(acc, tl.zeros_like(acc))
    # softplus(z) = log(1 + exp(z)); z >= 0 here. Threshold to avoid overflow in exp.
    thr: tl.constexpr = 20.0
    out = tl.where(zmax > thr, zmax, tl.log(1.0 + tl.exp(zmax)))

    y_ptrs = Y + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(y_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.contiguous()
        W = self.linear1.weight  # (N, K)
        B = self.linear1.bias    # (N,)
        M, K = x.shape
        N = W.shape[0]
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_max_softplus_kernel[grid](
            x, W, B, y, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y
