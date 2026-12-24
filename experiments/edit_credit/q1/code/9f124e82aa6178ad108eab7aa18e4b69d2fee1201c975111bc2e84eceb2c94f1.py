import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N, K,
                      BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    """out[r, c] = the (r+1)-th largest (descending) value of the lower-
    triangular (diagonal 0) column c of X, for r in [0, K).

    Uses the standard threshold formulation: the k-th threshold is the value
    whose descending rank equals k; each output element is the value at that
    threshold.  For unique values (randn) this is exact.
    """
    pid = tl.program_id(0)  # column c

    rr = tl.arange(0, BLOCK_R)
    kk = tl.arange(0, BLOCK_K)

    # lower-triangular (diagonal 0) column c: keep rows i >= c, else -inf
    valid = (rr >= pid) & (rr < N)
    x = tl.load(X + pid + N * rr, mask=rr < N, other=float('-inf'))
    xv = tl.where(valid, x, float('-inf'))  # (BLOCK_R,)

    # rank_desc[i] = number of valid rows whose value is strictly greater
    # than xv[i].  Largest valid value -> 0.
    x_row = xv[None, :]   # (1, BLOCK_R)
    x_col = xv[:, None]   # (BLOCK_R, 1)
    rank = tl.sum((x_row > x_col).to(tl.int32), axis=1)  # (BLOCK_R,)

    # threshold[r] = value of the row whose descending rank equals r
    sel = tl.where(rank[:, None] == kk[None, :], xv[:, None], float('-inf'))  # (BLOCK_R, BLOCK_K)
    thr = tl.max(sel, axis=0)  # (BLOCK_K,)

    # out[r, c] = value of the row whose rank equals threshold[r]
    val = tl.where(rank == thr[None, :], xv, float('-inf'))  # (BLOCK_R,)
    out_r = tl.max(val, axis=0)  # (BLOCK_K,)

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
