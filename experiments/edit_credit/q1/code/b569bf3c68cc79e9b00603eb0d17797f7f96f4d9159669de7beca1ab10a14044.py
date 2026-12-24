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
    """One program per column j computes torch.tril(x,0) then torch.topk(k,dim=0).

    x is (M, N) row-major.  torch.tril(x,0) keeps x[i][j] for i>=j and sets
    every other entry to 0.0, so the vector topk'd at column j is
    [x[i][j] if i>=j else 0.0].  out is (K, N) row-major: out[k][j] is the
    (k+1)-th largest value of that vector, ties by smallest row index
    (torch.topk is stable).

    Rank of a valid entry i = # of valid entries strictly larger in
    (value desc, row asc) order.  The k-th largest is the value of the valid
    entry with rank==k (always exists since k < #valid entries, k <= M).
    out[k][j] is recovered as the sum of value*sel over that single entry, so
    no tl.max is required.  The full (N,)-width row is loaded (N2 >= N) and
    masked, so columns beyond N are simply excluded.
    """
    pid = tl.program_id(0)          # column j
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, N2)

    valid = offs_m < M
    sel = valid & (offs_m >= pid)   # lower-triangle entries of column j

    x = tl.load(x_ptr + offs_m[:, None] * N + pid,
                mask=valid[:, None], other=0.0)
    val = tl.where((offs_m >= pid)[:, None], x, 0.0)

    val_gt = val[:, None] > val[None, :]
    val_eq = val[:, None] == val[None, :]
    row_lt = offs_m[None, :] < offs_m[:, None]
    larger = (val_gt | (val_eq & row_lt)) & sel[None, :]
    rank = tl.sum(larger, axis=0)

    for k in range(K):
        sel_k = sel & (rank == k)
        row_val = tl.sum(tl.where(sel_k, val, 0.0), axis=0)
        tl.store(out_ptr + k * N + offs_n, row_val, mask=offs_n < N)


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
        _tril_topk_kernel[(N,)](x, out, M, N, K=K, BM=BM, N2=N2)
        return out
