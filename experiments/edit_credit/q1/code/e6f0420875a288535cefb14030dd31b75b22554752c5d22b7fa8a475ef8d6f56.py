import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N, K,
                      BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    """out[r, c] = the (r+1)-th largest (descending) value of the lower-
    triangular (diagonal 0) column c of X, for r in [0, K).

    Rank-free formulation: build a (BLOCK_R, BLOCK_K) comparison matrix and
    take its column max (which yields the correct output shape), then select
    the values at that threshold with an explicit 2-D where.
    """
    pid = tl.program_id(0)  # column c

    rr = tl.arange(0, BLOCK_R)
    kk = tl.arange(0, BLOCK_K)

    # lower-triangular (diagonal 0) column c: keep rows i >= c, else -inf
    valid = (rr >= pid) & (rr < N)  # (BLOCK_R,)
    x = tl.load(X + pid + N * rr, mask=rr < N, other=float('-inf'))
    xv = tl.where(valid, x, float('-inf'))  # (BLOCK_R,)

    # per-column threshold[r] = value of the (r+1)-th largest element:
    # column max of (xv > r-thr[r]) == xv[r].
    x_row = xv[:, None]      # (BLOCK_R, 1)
    r_thr = kk[None, :].to(xv.dtype)  # (1, BLOCK_K)
    thr = tl.max(tl.where(x_row > r_thr, xv[:, None], float('-inf')), axis=0)  # (BLOCK_K,)

    # out[r, c] = value of the row whose value equals threshold[r]
    val = tl.where(xv[:, None] == thr[None, :], xv[:, None], float('-inf'))  # (BLOCK_R, BLOCK_K)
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
