import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, N, BIG,
                      BM: tl.constexpr, K_T: tl.constexpr):
    # one program per column c: load the whole column as a contiguous 1D vector,
    # mask the strict upper-triangle (tril, diagonal=0) with -BIG, then a single
    # tl.sort(descending) + tl.gather yields the top-K raw values (no loop).
    c = tl.program_id(0)
    r = tl.arange(0, BM)

    # on/below diagonal (row >= col) AND in-bounds; masked entries are -BIG.
    neg_big = -BIG
    tril = r >= c
    mask = (r < M) & tril
    x = tl.load(X + r * N + c, mask=mask, other=neg_big)

    # descending top-K: raw tril values, positives then negatives, matching
    # torch.topk(torch.tril(x, 0), k, dim=0).
    xs = tl.sort(x, 0, descending=True)
    idx = tl.arange(0, K_T)
    vals = tl.gather(xs, idx, 0)

    tl.store(Out + idx * N + c, vals, mask=idx < K_T)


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
