import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    # Each program handles one column; rows processed in blocks, running prefix sum.
    pid = tl.program_id(0)
    if pid >= n_cols:
        return
    acc = 0.0
    for r0 in range(0, n_rows, BLOCK):
        rows = r0 + tl.arange(0, BLOCK)
        mask = rows < n_rows
        vals = tl.load(x_ptr + rows * n_cols + pid, mask=mask, other=0.0)
        # round-half-to-even (banker's rounding), matching torch.round
        fl = tl.floor(vals)
        frac = vals - fl
        up = tl.floor(vals + 0.5)
        dn = tl.ceil(vals - 0.5)
        even = tl.where((fl % 2.0 == 0.0), fl, dn)
        vals = tl.where(frac == 0.5, even, up)
        partial = tl.cumsum(vals, axis=0)
        out = acc + partial
        tl.store(out_ptr + rows * n_cols + pid, out, mask=mask)
        acc += tl.sum(vals, axis=0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK = 128
        grid = (n_cols,)
        _round_cumsum_kernel[grid](x, out, n_rows, n_cols, BLOCK=BLOCK)
        return out
