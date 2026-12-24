import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, out_vals_ptr, out_idx_ptr, n_cols, k, min_val, max_val):
    row = tl.program_id(0)
    base = row * n_cols
    # Load the whole row
    cols = tl.arange(0, 64)
    mask = cols < n_cols
    vals = tl.load(x_ptr + base + cols, mask=mask, other=float('-inf'))
    # Iteratively select top-k
    for i in range(k):
        # find max value and its index
        max_val = tl.max(vals)
        max_idx = tl.argmax(vals, 0)
        # store
        clipped = tl.minimum(tl.maximum(max_val, min_val), max_val_)
        tl.store(out_vals_ptr + row * k + i, clipped)
        tl.store(out_idx_ptr + row * k + i, max_idx)
        # mask out the selected element
        vals = tl.where(cols == max_idx, float('-inf'), vals)


# fix: rename conflict
@triton.jit
def _topk_clip_kernel2(x_ptr, out_vals_ptr, out_idx_ptr, n_cols, k, min_val, max_val):
    row = tl.program_id(0)
    base = row * n_cols
    cols = tl.arange(0, 64)
    mask = cols < n_cols
    vals = tl.load(x_ptr + base + cols, mask=mask, other=float('-inf'))
    for i in range(k):
        mv = tl.max(vals)
        mi = tl.argmax(vals, 0)
        clipped = tl.minimum(tl.maximum(mv, min_val), max_val)
        tl.store(out_vals_ptr + row * k + i, clipped)
        tl.store(out_idx_ptr + row * k + i, mi)
        vals = tl.where(cols == mi, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out_vals = torch.empty((n_rows, self.k), device=x.device, dtype=x.dtype)
        out_idx = torch.empty((n_rows, self.k), device=x.device, dtype=torch.int64)
        grid = (n_rows,)
        _topk_clip_kernel2[grid](
            x, out_vals, out_idx, n_cols, self.k, self.min_val, self.max_val,
        )
        return out_vals, out_idx
