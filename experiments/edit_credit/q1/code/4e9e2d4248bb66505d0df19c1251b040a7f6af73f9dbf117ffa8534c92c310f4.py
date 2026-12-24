import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, K, BLOCK: tl.constexpr):
    # One program per column (pid). torch.tril(x, 0) zeros the strict upper
    # triangle; torch.topk(x, k, dim=0) keeps the K largest values of each
    # column, sorted descending, in the (M, K) output at position (row, rank).
    # Ties are broken by lower row index first (matches torch's stable topk).
    pid = tl.program_id(0)
    row_idx = tl.arange(0, BLOCK)
    mask = row_idx < M
    xptr = X + row_idx * M + pid
    x = tl.load(xptr, mask=mask, other=0.0)
    # upper triangle (row < col) becomes 0 after tril
    x = tl.where(row_idx >= pid, x, 0.0)

    # stable rank of each row = #values strictly greater + #equal values at an
    # earlier row, counting only valid rows (mask out padded lanes).
    gt = (x[None, :] > x[:, None]).to(tl.int32)      # [i, j]: x_j > x_i
    eq = (x[None, :] == x[:, None]).to(tl.int32)
    earlier = (row_idx[None, :] < row_idx[:, None]).to(tl.int32)
    jvalid = mask[None, :]
    rank = tl.sum(gt * jvalid, 1) + tl.sum(eq * earlier * jvalid, 1)

    keep = mask & (rank < K)
    # torch.topk(dim=0) output layout: element (row, rank)
    optr = Out + row_idx * K + rank
    tl.store(optr, x, mask=keep)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        M = x.shape[0]
        K = self.k
        out = torch.zeros((M, K), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(M)
        _tril_topk_kernel[(M,)](x, out, M, K, BLOCK=BLOCK)
        return out
