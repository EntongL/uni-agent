import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr,
                      M, N,
                      K: tl.constexpr,
                      BM: tl.constexpr):
    """Single program computes torch.tril(x,0) then torch.topk(x,k,dim=0).

    x is (M, N) row-major.  torch.tril(x,0) keeps x[i][j] for i>=j and sets
    every other entry to 0.0, so the vector topk'd along dim 0 at column j is
    [x[i][j] if i>=j else 0.0].  out is (K, N) row-major: out[k][j] is the
    (k+1)-th largest value of that vector, ties resolved by smallest row
    index (torch.topk is stable).

    Rank of a valid entry (i,j) = # of valid entries strictly larger in
    (value desc, row asc) order = # {m: sel[m] and (v[m] > v[i] or
    (v[m] == v[i] and m < i))}.  The k-th largest is the value whose rank==k
    (a valid entry always has rank < #valid entries, and k < #valid since
    k <= M).  out[k][j] is the sum of value*sel over the (single) entry with
    rank==k, so no tl.max is needed.
    """
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, N)

    valid = (offs_m < M)[:, None]
    tril = (offs_m[:, None] >= offs_n[None, :])
    sel = valid & tril

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=valid, other=0.0)
    val = tl.where(tril, x, 0.0)

    val_gt = val[:, :, None] > val[:, None, :]
    val_eq = val[:, :, None] == val[:, None, :]
    row_lt = offs_m[None, None, :] < offs_m[:, None, None]
    larger = (val_gt | (val_eq & row_lt)) & sel[:, None, :]
    rank = tl.sum(larger, axis=2)

    for k in range(K):
        sel_k = sel & (rank == k)
        row_val = tl.sum(tl.where(sel_k, val, 0.0), axis=0)
        tl.store(out_ptr + k * N + offs_n, row_val)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.k
        out = torch.empty((K, N), device=x.device, dtype=x.dtype)
        BM = triton.next_power_of_2(max(1, M))
        _tril_topk_kernel[(1,)](x, out, M, N, K=K, BM=BM)
        return out
