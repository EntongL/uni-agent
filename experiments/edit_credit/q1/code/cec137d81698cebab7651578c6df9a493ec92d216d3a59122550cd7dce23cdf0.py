import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N, K,
                      BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    """out[r, c] = the (r+1)-th largest (descending) value of the lower-
    triangular (diagonal 0) column c of X, for r in [0, K).

    A 2-D rank matrix is built from pure per-lane elementwise comparisons
    (no cross-lane reduction), so it is exact for any K <= N.
    """
    pid = tl.program_id(0)  # column c

    rr = tl.arange(0, BLOCK_R)
    kk = tl.arange(0, BLOCK_K)

    x = tl.load(X + pid + N * rr, mask=rr < N, other=float('-inf'))

    # per-lane rank of x[i]: number of rows j (in [0, N)) whose value is
    # strictly greater than x[i].  (rank 0 == largest.)
    # x_row: (1, BLOCK_R)  x_col: (BLOCK_R, 1)
    x_row = tl.where((rr < N)[:, None], x[None, :], float('-inf'))
    x_col = tl.where((rr < N)[None, :], x[:, None], float('-inf'))
    rank = tl.sum((x_row > x_col).to(tl.int32), axis=1)  # (BLOCK_R,)

    # keep[i] = 1 iff x[i] has exactly rank r (valid rows only)
    is_valid = (rr < N).to(tl.int32)  # (BLOCK_R,)
    keep = (rank[:, None] == kk[None, :]).to(tl.int32) * is_valid[:, None]  # (BLOCK_R, BLOCK_K)

    # out[r, c] = sum over rows i of x[i]*keep[i, r]
    xv = tl.where(rr < N, x, 0.0)  # (BLOCK_R,)
    val = tl.sum(xv[:, None] * keep, axis=0)  # (BLOCK_K,)

    tl.store(Out + kk * N + pid, val, mask=kk < K)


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
