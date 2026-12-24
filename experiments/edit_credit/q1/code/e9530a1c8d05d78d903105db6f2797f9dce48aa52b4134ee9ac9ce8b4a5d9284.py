import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_hardshrink_kernel(
    X, W, Out,
    M, N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # X: (M, K) row-major
    # W: (N, K) row-major  (nn.Linear weight)
    # Compute Y = X @ W.T  (M, N), then Out[i] = hardshrink(diag(Y)[i])
    # for i in [0, min(M, N)).
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, K):
        a = tl.load(X + offs_m[:, None] * K + k0, mask=mask_m[:, None], other=0.0)
        b = tl.load(W + offs_n[None, :] * K + k0)
        acc += a * b

    # diagonal: element (i, i) where offs_m == offs_n
    diag = tl.sum(tl.where(offs_m[:, None] == offs_n[None, :], acc, 0.0), axis=1)
    diag = tl.where(tl.abs(diag) > 0.5, diag, 0.0)
    tl.store(Out + offs_m, diag, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        M = x.shape[0]
        K = self.linear.in_features
        N = self.linear.out_features
        out_len = min(M, N)
        out = torch.empty(out_len, dtype=x.dtype, device=x.device)
        BN = triton.next_power_of_2(N)
        BM = 16
        grid = ((M + BM - 1) // BM,)
        _diag_hardshrink_kernel[grid](
            x, self.linear.weight, out, M, N,
            K=K, BM=BM, BN=BN,
        )
        return out
