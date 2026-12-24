import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_max_and_kernel(
    x_ptr, out_ptr,
    rows, cols,
    threshold1, threshold2,
    BLOCK: tl.constexpr,
):
    col = tl.program_id(0)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < cols
    row_offs = tl.arange(0, BLOCK)
    row_mask = row_offs < rows
    full_mask = row_mask[:, None] & mask[None, :]
    x_vals = tl.load(x_ptr + row_offs[:, None] * cols + offs[None, :], mask=full_mask, other=0.0)
    # max over rows (dim=0)
    result = tl.max(tl.where(full_mask, x_vals, float('-inf')), axis=0)
    # mask1 = (x >= t1) | (x <= t2)
    m1 = (x_vals >= threshold1) | (x_vals <= threshold2)
    # logical_and(mask1, result): result broadcast, treated as bool (nonzero)
    out = m1 & (result[None, :] != 0)
    tl.store(out_ptr + row_offs[:, None] * cols + offs[None, :], out, mask=full_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, threshold1, threshold2):
        super(ModelNew, self).__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK = 64
        grid = (triton.cdiv(cols, BLOCK),)
        _logical_or_max_and_kernel[grid](
            x, out, rows, cols,
            self.threshold1, self.threshold2,
            BLOCK=BLOCK,
        )
        return out
