import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, out_vals_ptr, out_idx_ptr,
                       num_rows, cols, k, min_val, max_val,
                       BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    # Load the row
    col_offsets = tl.arange(0, BLOCK_COLS)
    mask = col_offsets < cols
    vals = tl.load(x_ptr + row * cols + col_offsets, mask=mask, other=float('-inf'))

    # Iteratively select top-k values and their indices
    for i in range(k):
        # Find max value and its index
        max_val_cur = tl.max(vals)
        # Find index of max (first occurrence)
        max_idx = tl.argmax(vals, axis=0)
        # Store result
        clipped = tl.minimum(tl.maximum(max_val_cur, min_val), max_val)
        tl.store(out_vals_ptr + row * k + i, clipped)
        tl.store(out_idx_ptr + row * k + i, max_idx)
        # Mask out the selected element
        vals = tl.where(col_offsets == max_idx, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        num_rows, cols = x.shape
        out_vals = torch.empty((num_rows, self.k), dtype=x.dtype, device=x.device)
        out_idx = torch.empty((num_rows, self.k), dtype=torch.int32, device=x.device)

        # Next power of 2 for cols
        BLOCK_COLS = triton.next_power_of_2(cols)
        grid = (num_rows,)
        _topk_clip_kernel[grid](
            x, out_vals, out_idx,
            num_rows, cols, self.k, self.min_val, self.max_val,
            BLOCK_COLS=BLOCK_COLS,
        )
        return out_vals, out_idx
