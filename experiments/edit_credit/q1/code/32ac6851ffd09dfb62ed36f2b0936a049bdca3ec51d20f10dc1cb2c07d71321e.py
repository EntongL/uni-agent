import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, N, BIG,
                      BM: tl.constexpr, K_T: tl.constexpr):
    # one program per column c. Load the column as a contiguous 1D vector
    # (stride-1), mask the strict upper-triangle (tril, diagonal=0) with -BIG,
    # then iteratively take the per-column max (a plain 1D tl.max, no axis).
    # Each program owns a private copy, so re-masking never affects others.
    c = tl.program_id(0)
    r = tl.arange(0, BM)

    neg_big = -BIG
    tril = r >= c
    mask = (r < M) & tril
    x = tl.load(X + r * N + c, mask=mask, other=neg_big)

    # descending top-K raw values (positives then negatives) == torch.topk.
    for kk in tl.static_range(K_T):
        m = tl.max(x)               # scalar: max over the column
        tl.store(Out + kk * N + c, m)
        # drop every entry equal to m (private copy, only this column mutates)
        x = tl.where(x == m, neg_big, x)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.k
        BM = 1
        while BM < M:
            BM *= 2
        BIG = float(torch.finfo(x.dtype).max)
        out = torch.empty((K, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(N,)](
            x, out, M, N, BIG,
            BM=BM, K_T=K,
        )
        return out
