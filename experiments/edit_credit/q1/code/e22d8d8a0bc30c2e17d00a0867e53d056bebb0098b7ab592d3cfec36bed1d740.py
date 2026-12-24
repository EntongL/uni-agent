import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, y_ptr, idx_ptr, N, M, BM: tl.constexpr):
    # Per-row stable ascending sort of erf(x) along dim 1, via repeated argmin.
    # All selection ops are rank-1 [BM] <-> rank-1 [BM] broadcasts (safe in every
    # Triton build); no [BN,BM] reduction/broadcast is used.
    row = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    row_off = row * N
    mask_m = offs_m < M
    BIG = N * M

    vals = tl.load(x_ptr + row_off + offs_m, mask=mask_m, other=float('inf'))
    vals = tl.erf(vals)

    idxv = offs_m // M          # output rank (column) each M-slot belongs to
    valid = (offs_m < M) & (idxv < N)

    chosen = tl.zeros([BM], dtype=tl.int32)
    for j in tl.range(0, N):
        joff = j * M + offs_m
        sel = (chosen == joff) & valid
        cur = tl.where(sel, float('inf'), vals)      # [BM]
        mrow = tl.min(cur, axis=0)                    # scalar
        cand = (cur == mrow) & valid                  # [BM]
        first = tl.min(tl.where(cand, joff, BIG), axis=0)   # scalar
        chosen = tl.where(offs_m == first, joff, chosen)
        tl.store(y_ptr + row * N + j, mrow)
        tl.store(idx_ptr + row * N + j, first // M)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        BM = triton.next_power_of_2(M)
        y = torch.empty_like(x)
        idx = torch.empty((M, N), dtype=torch.int64, device=x.device)
        _erf_sort_kernel[(M,)](x, y, idx, N, M, BM=BM)
        return y, idx
