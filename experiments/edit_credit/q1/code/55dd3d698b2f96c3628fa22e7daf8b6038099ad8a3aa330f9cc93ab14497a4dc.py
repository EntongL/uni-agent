import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, K, BLOCK: tl.constexpr):
    # Each program handles one column (pid). torch.tril(x, 0) sets the upper
    # triangle to 0; torch.topk(x, k, dim=0) returns the K largest values of
    # each column sorted descending into out[0..K-1][col]. Ties are broken by
    # row index (lower row first) to match torch's stable topk ordering.
    pid = tl.program_id(0)
    row_idx = tl.arange(0, BLOCK)
    mask = row_idx < M
    xptr = X + row_idx * M + pid
    x = tl.load(xptr, mask=mask, other=0.0)
    # upper triangle (row < col) becomes 0 after tril
    x = tl.where(row_idx >= pid, x, 0.0)

    # stable rank: #values strictly greater + #equal values at an earlier row
    gt = (x[None, :] > x[:, None]).to(tl.int32)      # [i, j]: x_j > x_i
    eq = (x[None, :] == x[:, None]).to(tl.int32)
    earlier = (row_idx[None, :] < row_idx[:, None]).to(tl.int32)
    valid = (row_idx < M)
    # only count valid columns j
    jvalid = valid[None, :]
    rank = tl.sum(gt * jvalid, 1) + tl.sum(eq * earlier * jvalid, 1)

    keep = (row_idx < M) & (rank < K)
    optr = Out + rank * M + pid
    tl.store(optr, x, mask=keep)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        M = x.shape[0]
        K = self.k
        out = torch.zeros((K, M), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(M)
        _tril_topk_kernel[(M,)](x, out, M, K, BLOCK=BLOCK)
        return out
