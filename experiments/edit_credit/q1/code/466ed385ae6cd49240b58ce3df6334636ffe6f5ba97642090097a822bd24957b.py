import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr,
                      M, N, K,
                      BM: tl.constexpr):
    """Per-column: replicate torch.tril(x,0) then torch.topk(x,k,dim=0).

    x is (M, N) row-major.  Column j keeps rows i where i >= j.
    torch.tril(x, 0) keeps those and sets every other entry to 0.0, so the
    column vector being topk'd is exactly [x[i][j] if i>=j else 0.0].
    out is (K, N) row-major: out[k][j] = (k+1)-th largest value of that
    vector, ties resolved by smallest row index (torch.topk is stable).
    """
    pid = tl.program_id(0)          # column j
    offs_m = tl.arange(0, BM)
    offs_k = tl.arange(0, K)

    valid = offs_m < M
    tril_mask = offs_m >= pid        # lower triangle (row index >= col index j)

    # masked lanes: value 0.0 (matches torch.tril) but excluded from the rank test
    x = tl.load(x_ptr + offs_m[:, None] * N + pid,
                mask=valid[:, None], other=0.0)
    val = tl.where(tril_mask[:, None], x, 0.0)
    sel_valid = valid & tril_mask

    # rank[i] = number of valid entries that are (value, row) strictly smaller
    # than entry i, i.e. strictly larger in (value desc, row asc) order.
    # For a valid entry i: rank[i] = # {m: sel_valid[m] and (val[m] > val[i] or
    # (val[m] == val[i] and m < i))}.  The k-th largest value is the value of
    # the valid entry whose rank == k (exists because k < number of valid
    # entries, which holds since k <= M).
    val_gt = val[:, None] > val[None, :]
    val_eq = val[:, None] == val[None, :]
    row_lt = offs_m[None, :] < offs_m[:, None]
    larger = (val_gt | (val_eq & row_lt)) & sel_valid[None, :]
    rank = tl.sum(larger, axis=0)

    for k in range(K):
        sel = sel_valid & (rank == k)
        row_max = tl.max(tl.where(sel, val, float('-inf')))
        tl.store(out_ptr + k * N + pid, row_max)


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
        _tril_topk_kernel[(N,)](x, out, M, N, K, BM=BM)
        return out
