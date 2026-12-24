import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    # x is (n_rows, n_cols). argsort along dim=1, then sin.
    # Each program handles one row.
    # Use iterative min-selection to avoid large BLOCK x BLOCK tensors.
    row = tl.program_id(0)
    base = row * n_cols

    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    vals = tl.load(x_ptr + base + cols, mask=mask, other=float('inf'))

    # Iteratively find the minimum, record its index, then mask it out
    for i in range(BLOCK):
        # Find the minimum value
        min_val = tl.min(vals)
        # Find index of first occurrence of min_val
        is_min = (vals == min_val) & (cols < n_cols)
        min_index = tl.min(tl.where(is_min, cols, BLOCK))

        # Store sin(min_index) at position i
        sin_val = tl.sin(min_index.to(tl.float32))
        tl.store(out_ptr + base + i, sin_val)

        # Mask out the selected element
        vals = tl.where(cols == min_index, float('inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty((n_rows, n_cols), dtype=torch.float32, device=x.device)
        BLOCK = triton.next_power_of_2(n_cols)
        _argsort_sin_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out
