import torch
import triton
import triton.language as tl


@triton.jit
def _min_clamp_kernel(x_ptr, out_ptr, rows, cols, block_cols: tl.constexpr):
    pid = tl.program_id(0)
    row_off = pid * tl.arange(0, 1)
    col_base = 0
    result = tl.full([1], float('inf'), dtype=tl.float32)
    while col_base < cols:
        col_off = col_base + tl.arange(0, block_cols)
        mask = col_off < cols
        row_vals = tl.load(x_ptr + row_off * cols + col_off, mask=mask, other=float('inf'))
        row_min = tl.min(row_vals)
        result = tl.minimum(result, row_min)
        col_base += block_cols
    # Now compute min(x, row_min) for this row
    col_base = 0
    while col_base < cols:
        col_off = col_base + tl.arange(0, block_cols)
        mask = col_off < cols
        row_vals = tl.load(x_ptr + row_off * cols + col_off, mask=mask, other=0.0)
        clamped = tl.minimum(row_vals, result)
        tl.store(out_ptr + row_off * cols + col_off, clamped, mask=mask)
        col_base += block_cols


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        if x.dim() == 2:
            rows = x.shape[0]
            cols = x.shape[1]
            block_cols = 128
            grid = (rows,)
            _min_clamp_kernel[grid](x, out, rows, cols, block_cols=block_cols)
        else:
            # Fallback for non-2D: use torch
            sorted_x, _ = torch.sort(x, dim=self.dim)
            min_val = torch.amin(sorted_x, dim=self.dim)
            out = torch.minimum(x, min_val.unsqueeze(dim=self.dim).expand_as(x))
        return out
