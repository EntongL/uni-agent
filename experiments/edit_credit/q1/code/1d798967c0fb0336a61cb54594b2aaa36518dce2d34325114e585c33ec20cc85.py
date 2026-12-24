import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N, K,
                      BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr):
    """Compute, for each column c, the K-th largest (descending rank r in
    [0, K)) element of the lower-triangular (diagonal 0) matrix X.

    out[r, c] = X[row, c] where row is the (r+1)-th largest valid row index.
    Each (r, c) pair is handled by its own warp so no intra-block
    synchronization is required.
    """
    pid = tl.program_id(0)
    r = pid // N
    c = pid % N

    row0 = r
    base = c + N * (row0 + tl.arange(BLOCK_R))

    # lower-triangular mask: keep X[row, c] only when row >= c
    valid = (row0 + tl.arange(BLOCK_R)) >= c
    x = tl.load(X + base, mask=valid, other=float('-inf'))

    # number of valid rows with value strictly greater than x
    greater = tl.sum((x > x).to(tl.int32), axis=0)
    keep = (greater == r) & valid

    val = tl.sum(tl.where(keep, x, 0.0), axis=0)
    tl.store(Out + r * N + c, val)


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

        BLOCK_R = triton.next_power_of_2(N)
        BLOCK_N = 32
        _tril_topk_kernel[(K * N,)](x, out, N, K,
                                    BLOCK_N=BLOCK_N, BLOCK_R=BLOCK_R)
        return out
