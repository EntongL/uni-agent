import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, values_ptr, indices_ptr, k, min_val, max_val,
                       n_rows, row_len, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row < n_rows:
        base = row * row_len
        # Load the full row (row_len <= BLOCK)
        cols = tl.arange(0, BLOCK)
        mask = cols < row_len
        vals = tl.load(x_ptr + base + cols, mask=mask, other=float('-inf'))

        # Iteratively select top-k values and their indices
        for i in range(k):
            # Find max value and its index
            max_val = tl.max(vals)
            max_idx = tl.argmax(vals, axis=0)
            # Store clipped value and index
            tl.store(values_ptr + row * k + i, tl.minimum(tl.maximum(max_val, min_val), max_val))
            tl.store(indices_ptr + row * k + i, max_idx)
            # Mask out the selected element
            vals = tl.where(cols == max_idx, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        n_rows, row_len = x.shape
        values = torch.empty((n_rows, self.k), device=x.device, dtype=x.dtype)
        indices = torch.empty((n_rows, self.k), device=x.device, dtype=torch.int64)
        BLOCK = triton.next_power_of_2(row_len)
        _topk_clip_kernel[(n_rows,)](
            x, values, indices,
            self.k, self.min_val, self.max_val,
            n_rows, row_len,
            BLOCK=BLOCK,
        )
        return values, indices
