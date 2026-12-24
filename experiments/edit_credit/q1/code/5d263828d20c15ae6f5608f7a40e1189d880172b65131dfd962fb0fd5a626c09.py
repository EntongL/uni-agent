import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, out_values_ptr, out_indices_ptr,
                       k: tl.constexpr, min_val, max_val,
                       rows, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= rows:
        return
    # Load the full row
    col_offsets = tl.arange(0, BLOCK)
    mask = col_offsets < cols
    row_vals = tl.load(x_ptr + row * cols + col_offsets, mask=mask, other=float('-inf'))
    row_idx = col_offsets

    # Iteratively select top-k
    for i in range(k):
        # Find max value and its index
        max_val = tl.max(row_vals)
        # Find index of max (first occurrence)
        max_idx = tl.min(tl.where(row_vals == max_val, row_idx, cols))
        # Store clipped value and index
        clipped = tl.minimum(tl.maximum(max_val, min_val), max_val)
        tl.store(out_values_ptr + row * k + i, clipped)
        tl.store(out_indices_ptr + row * k + i, max_idx)
        # Remove this element
        row_vals = tl.where(row_idx == max_idx, float('-inf'), row_vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        rows, cols = x.shape
        out_values = torch.empty((rows, self.k), device=x.device, dtype=x.dtype)
        out_indices = torch.empty((rows, self.k), device=x.device, dtype=torch.int64)
        BLOCK = triton.next_power_of_2(cols)
        grid = (rows,)
        _topk_clip_kernel[grid](
            x, out_values, out_indices,
            k=self.k, min_val=self.min_val, max_val=self.max_val,
            rows=rows, cols=cols, BLOCK=BLOCK,
        )
        return out_values, out_indices
