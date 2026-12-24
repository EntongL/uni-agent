import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N, K,
                      BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    """out[r, c] = the (r+1)-th largest (descending) value of the lower-
    triangular (diagonal 0) column c of X, for r in [0, K).

    Per-lane rank is computed as a 2-D column reduction (the standard
    shape-preserving form) rather than a 1-D reduction.  For each valid row i
    of column c, rank[i] = number of valid rows whose value is strictly
    greater than x[i] (0 == largest).  out[r, c] is the value at the lane
    whose rank equals r.  Only elementwise ops plus a single integer
    column-reduction are used; no -inf is produced.
    """
    pid = tl.program_id(0)  # column c

    rr = tl.arange(0, BLOCK_R)
    kk = tl.arange(0, BLOCK_K)

    # valid lower-triangular rows of column c: row i >= c (and i < N)
    valid = (rr >= pid) & (rr < N)  # (BLOCK_R,)
    x = tl.load(X + pid + N * rr, mask=rr < N, other=0.0)
    xv = tl.where(valid, x, 0.0)    # (BLOCK_R,)

    # descending rank per lane via a 2-D column reduction:
    # cmp_gt[j, i] = 1 iff row j is valid and x[j] > x[i]
    x_row = tl.where(valid[:, None], x[:, None], 0.0)  # (BLOCK_R, 1)
    x_col = tl.where(valid[None, :], x[None, :], 0.0)  # (1, BLOCK_R)
    cmp_gt = (x_row > x_col) & valid[:, None]          # (BLOCK_R, BLOCK_R)
    rank = tl.sum(cmp_gt.to(tl.int32), axis=0)         # (BLOCK_R,)

    # out[r, c] = value at the lane whose rank equals r
    val = tl.where(rank[:, None] == kk[None, :], xv[:, None], 0.0)  # (BLOCK_R, BLOCK_K)
    out_r = tl.sum(val, axis=0)  # (BLOCK_K,)

    tl.store(Out + kk * N + pid, out_r, mask=kk < K)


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
        BLOCK_K = triton.next_power_of_2(K)
        _tril_topk_kernel[(N,)](x, out, N, K,
                                BLOCK_R=BLOCK_R, BLOCK_K=BLOCK_K)
        return out
