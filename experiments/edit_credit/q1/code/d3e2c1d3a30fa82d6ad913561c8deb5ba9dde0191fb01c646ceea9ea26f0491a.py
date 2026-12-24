import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N, K,
                      BLOCK_R: tl.constexpr):
    """out[r, c] = the (r+1)-th largest (descending) value of the lower-
    triangular (diagonal 0) column c of X, for r in [0, K).

    One program per (r, c).  Each program scans the valid rows i >= c of
    column c, finds the row i* whose descending rank equals r (number of
    valid rows strictly greater), and writes X[i*, c].  The result of a given
    (r, c) lane depends only on that lane's own value, so the cross-lane
    integer count reduction cannot corrupt other elements.
    """
    pid = tl.program_id(0)
    r = pid // N
    c = pid % N

    rr = tl.arange(0, BLOCK_R)
    base = c + N * rr

    # valid lower-triangular rows of column c: row i >= c (and i < N)
    valid = (rr >= c) & (rr < N)
    x = tl.load(X + base, mask=rr < N, other=0.0)
    xv = tl.where(valid, x, 0.0)

    # descending rank of lane i: number of valid rows j with xj > xi
    x_row = tl.where(valid[None, :], x[None, :], 0.0)  # (1, BLOCK_R)
    x_col = tl.where(valid[:, None], x[:, None], 0.0)  # (BLOCK_R, 1)
    cmp_gt = (x_row > x_col) & valid[None, :]          # (BLOCK_R, BLOCK_R)
    rank = tl.sum(cmp_gt.to(tl.int32), axis=1)         # (BLOCK_R,)

    # the row whose descending rank equals r is the r-th largest element
    sel = (rank == r) & valid
    idx = tl.sum(tl.where(sel, rr, 0).to(tl.int32), axis=0)
    outv = tl.load(X + c + N * idx)

    tl.store(Out + r * N + c, outv)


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
        _tril_topk_kernel[(K * N,)](x, out, N, K, BLOCK_R=BLOCK_R)
        return out
