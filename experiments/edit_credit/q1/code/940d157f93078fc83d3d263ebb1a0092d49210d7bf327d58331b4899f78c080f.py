import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N,
                      K: tl.constexpr,
                      BLOCK_N: tl.constexpr):
    """Column-wise top-K of a lower-triangular (diagonal 0) matrix.

    The reference computes torch.tril(x, 0) then torch.topk(x, k=K, dim=0)
    and returns (K, N): for each column c the K largest values in descending
    order.  Column c after torch.tril holds the real values X[0..c, c] plus
    (N-1-c) zeros from the zeroed upper region.  We materialise the full
    column, sort it ascending with tl.sort (equal values keep their row
    order), and read the last K (largest) in descending order.
    """
    c = tl.program_id(0)
    i = tl.arange(0, BLOCK_N)

    # full column c after torch.tril(x, 0): rows > c are zero
    col = tl.load(X + i * N + c, mask=(i < N), other=0.0)
    col = tl.where(i <= c, col, 0.0)

    # ascending sort; largest K are the last K slots
    s = tl.sort(col)

    # out[r, c] = r-th largest, descending
    r = tl.arange(0, BLOCK_N)
    val = tl.sum(tl.where(r[None, :] == (BLOCK_N - 1 - i)[:, None],
                          s[None, :], 0.0), 1)
    tl.store(Out + r * N + c, val, mask=r < K)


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
        _tril_topk_kernel[(N,)](x, out, N, K=K, BLOCK_N=BLOCK_N)
        return out
