import torch
import triton
import triton.language as tl


@triton.jit
def _probe_bmm_sum(X, Y, OUT, B, M, K, N,
                   BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    # Single program (grid = (1,)). Loop over all batches b and accumulate the
    # full bmm tile sum for each, then store the grand total.
    # Order == reference torch.sum(bmm(x, y)).
    # Loads are masked so tiles that exceed M/K/N contribute exactly 0.0.
    total = tl.zeros((), dtype=X.dtype.element_ty)
    for b in range(0, B):
        offs_m = tl.arange(0, BM)
        offs_k = tl.arange(0, BK)
        offs_n = tl.arange(0, BN)
        x_ptr = X + (b * M + offs_m)[:, None] * K + offs_k[None, :]
        y_ptr = Y + (b * K + offs_k)[:, None] * N + offs_n[None, :]
        acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
        for kk in range(0, tl.cdiv(K, BK)):
            k_off = kk * BK + offs_k
            x_mask = (offs_m < M)[:, None] & (k_off < K)[None, :]
            y_mask = (k_off < K)[:, None] & (offs_n < N)[None, :]
            a = tl.load(x_ptr, mask=x_mask, other=0.0)   # (BM, BK) [m, k]
            bm = tl.load(y_ptr, mask=y_mask, other=0.0)  # (BK, BN) [k, n]
            prod = a[:, :, None] * bm[None, :, :]        # (BM, BK, BN)
            acc += tl.sum(prod, axis=1)                  # (BM, BN)
            x_ptr += BK
            y_ptr += BK * N
        total += tl.sum(tl.sum(acc, axis=1), axis=0)
    tl.store(OUT, total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        dtype = x.dtype
        out = torch.empty((), device=x.device, dtype=dtype)
        BM = 16
        BK = 16
        BN = 16
        _probe_bmm_sum[(1,)](x, y, out, B, M, K, N, BM=BM, BK=BK, BN=BN)
        return out
