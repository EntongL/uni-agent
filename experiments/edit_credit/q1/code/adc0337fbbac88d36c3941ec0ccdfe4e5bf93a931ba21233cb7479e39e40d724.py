import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N, K,
                      BLOCK_N: tl.constexpr):
    """Column-wise top-K over a lower-triangular (diagonal 0) matrix.

    torch.topk(x, k=K, dim=0) returns, for every column c, the K largest
    values of that column in descending order (out[r, c], r in [0, K)).
    The input is the lower-triangular part of X (upper-triangular entries
    are zeroed by torch.tril), so column c holds X[0..c, c] plus (N-1-c)
    zeros from the zeroed upper-triangular region.  We materialise the full
    column, sort it ascending with tl.sort, and take the last K (largest).
    """
    c = tl.program_id(0)
    i = tl.arange(0, BLOCK_N)

    # full column c after torch.tril(x, 0): rows > c are zero
    col = tl.load(X + i * N + c, mask=(i < N), other=0.0)
    col = tl.where(i <= c, col, 0.0)

    # ascending sort -> largest values are the last K slots
    s = tl.sort(col)

    # gather descending top-K: r-th output = (BLOCK_N - 1 - r)-th sorted
    r = tl.arange(0, BLOCK_N)
    desc = s[BLOCK_N - 1 - r]
    tl.store(Out + r * N + c, desc, mask=r < K)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[1]
        K = self.k
        out = torch.empty((K, N), dtype=x.dtype, device=x.device)

        BLOCK_N = max(triton.next_power_of_2(N), 2)
        _tril_topk_kernel[(N,)](x, out, N, K, BLOCK_N=BLOCK_N)
        return out
