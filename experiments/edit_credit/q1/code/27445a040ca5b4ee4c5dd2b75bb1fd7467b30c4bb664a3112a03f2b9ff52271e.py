import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N,
                      K: tl.constexpr,
                      BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Column-wise top-K over a lower-triangular (diagonal 0) matrix.

    torch.topk(x, k=K, dim=0) returns, for every column c, the K largest
    values of that column in descending order (out[r, c], r in [0, K)).
    After torch.tril(x, 0) the input is lower-triangular: column c holds the
    real values X[0..c, c] plus (N-1-c) zeros from the zeroed upper region.
    We materialise that full column and, for each rank r, take the r-th
    largest element: threshold = the (r+1)-th largest value, gathered by its
    occurrence rank (tl.cumsum) so equal values are handled exactly.
    """
    c = tl.program_id(0)
    i = tl.arange(0, BLOCK_N)
    kk = tl.arange(0, BLOCK_K)

    # full column c after torch.tril(x, 0): rows > c are zero
    col = tl.load(X + i * N + c, mask=(i < N), other=0.0)
    col = tl.where(i <= c, col, 0.0)

    # occurrence rank of each element within its value (1-based), ascending
    occ = tl.cumsum((tl.arange(0, BLOCK_N) == i).to(tl.int32))
    # number of elements strictly greater than each element
    gt = tl.max(tl.where(col[:, None] < col[None, :], 1, 0), 0)

    # out[r, c] = r-th largest, descending
    for r in tl.static_range(K):
        thr = tl.sum(tl.where((gt == r) & (kk == occ - 1), col, 0.0))
        cnt = tl.sum((gt == r).to(tl.int32))
        val = tl.sum(tl.where((col == thr) & (kk == cnt - 1), col, 0.0))
        tl.store(Out + r * N + c, val)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[1]
        K = int(self.k)
        out = torch.empty((K, N), dtype=x.dtype, device=x.device)

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(N)
        _tril_topk_kernel[(N,)](x, out, N, K=K,
                                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
