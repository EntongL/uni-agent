import torch
import triton
import triton.language as tl


@triton.jit
def _max_sort_kernel(x_ptr, max_ptr, sorted_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + cols)
    # max
    max_val = tl.max(vals)
    tl.store(max_ptr + row, max_val)
    # sort descending via iterative argmax
    for i in range(N):
        m = tl.max(vals)
        idx = tl.argmax(vals, axis=0)
        tl.store(sorted_ptr + row * N + i, m)
        # mask out the selected element
        vals = tl.where(cols == idx, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, num_inputs):
        super(ModelNew, self).__init__()
        self.num_inputs = num_inputs

    def forward(self, x):
        x = x.contiguous()
        rows, N = x.shape
        max_value = torch.empty(rows, device=x.device, dtype=x.dtype)
        sorted_input = torch.empty(rows, N, device=x.device, dtype=x.dtype)
        _max_sort_kernel[(rows,)](x, max_value, sorted_input, N)
        return max_value, sorted_input
