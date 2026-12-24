import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_row_kernel(X, OUT_VAL, OUT_IDX, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # Compute erf of the row (in place over the loaded tile).
    vals = tl.load(X + row * N + cols, mask=mask, other=0.0)
    vals = tl.erf(vals)

    # Original positions (== torch.argsort / sort index base).
    pos = cols.to(tl.int32)

    # Insertion sort over the 1D tile along the last dimension.
    # Matches torch.sort: ascending, stable, ties broken by lower original index.
    for j in range(1, N):
        v = tl.sum(tl.where(cols == j, vals, 0.0))          # fp32 key value
        p = tl.sum(tl.where(cols == j, pos, 0.0).to(tl.int32))  # int32 key index
        # Insert key v at the first position k (scanning from the right)
        # where key <= vals[k].  Scanning from the right and taking the first
        # match keeps the earlier (lower-index) element on ties -> stable.
        ge = (vals <= v).to(tl.int32)
        first_ge = tl.sum(ge * (BLOCK_SIZE - 1 - cols))
        # Shift the window [first_ge, j) one step to the right.
        shift = (cols >= first_ge) & (cols < j)
        vals = tl.where(shift, tl.where(cols == j - 1, 0.0, vals), vals)
        vals = tl.where(cols == first_ge, v, vals)
        pos = tl.where(shift, tl.where(cols == j - 1, 0, pos), pos)
        pos = tl.where(cols == first_ge, p, pos)

    tl.store(OUT_VAL + row * N + cols, vals, mask=mask)
    tl.store(OUT_IDX + row * N + cols, pos, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        rows = x.shape[0]
        N = x.shape[1]
        out_val = torch.empty_like(x)
        out_idx = torch.empty(x.shape, device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_row_kernel[(rows,)](x, out_val, out_idx, N, BLOCK_SIZE=BLOCK_SIZE)
        return out_val, out_idx
