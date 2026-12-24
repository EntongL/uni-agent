import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr,
                      M, N,
                      K: tl.constexpr,
                      BM: tl.constexpr,
                      N2: tl.constexpr):
    """Single program computes torch.tril(x,0) then torch.topk(x,k,dim=0).

    x is (M, N) row-major.  torch.tril(x,0) keeps x[i][j] for i>=j and sets
    every other entry to 0.0, so the vector topk'd along dim 0 at column j is
    [x[i][j] if i>=j else 0.0].  out is (K, N) row-major: out[k][j] is the
    (k+1)-th largest value of that vector, ties by smallest row index
    (torch.topk is stable).

    Rank of a valid entry (i,j) = # of valid entries strictly larger in
    (value desc, row asc) order = # {m: sel[m,j] and (v[m,j] > v[i,j] or
    (v[m,j] == v[i,j] and m < i))}.  The k-th largest is the value whose
    rank==k (a valid entry always has rank < #valid, and k < #valid since
    k <= M).  out[k][j] is the sum of value*sel over that single entry, so no
    tl.max is needed.  Loads/stores are full-tile vector ops guarded by masks.
    """
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, N2)

    in_col = offs_n < N
    valid = (offs_m < M)[:, None] & in_col[None, :]
    sel = valid & (offs_m[:, None] >= offs_n[None, :])

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=valid, other=0.0)
    val = tl.where(sel, x, 0.0)

    val_gt = val[:, :, None] > val[:, None, :]
    val_eq = val[:, :, None] == val[:, None, :]
    row_lt = offs_m[None, None, :] < offs_m[:, None, None]
    larger = (val_gt | (val_eq & row_lt)) & sel[:, None, :]
    rank = tl.sum(larger, axis=2)

    for k in range(K):
        sel_k = sel & (rank == k)
        row_val = tl.sum(tl.where(sel_k, val, 0.0), axis=0)
        tl.store(out_ptr + k * N + offs_n, row_val, mask=in_col)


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
        N2 = min(triton.next_power_of_2(max(1, N)), 128)
        _tril_topk_kernel[(1,)](x, out, M, N, K=K, BM=BM, N2=N2)
        return out
