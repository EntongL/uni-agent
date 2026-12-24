import torch
import triton
import triton.language as tl


@triton.jit
def _max_sort_kernel(x_ptr, max_ptr, sorted_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    tl.store(max_ptr + row, tl.max(vals, axis=0))
    # descending sort via repeated max extraction
    for i in range(N):
        m = tl.max(vals, axis=0)
        tl.store(sorted_ptr + row * N + i, m)
        vals = tl.where(offs == tl.argmax(vals, axis=0), float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, num_inputs):
        super(ModelNew, self).__init__()
        self.num_inputs = num_inputs

    def forward(self, x):
        x = x.contiguous()
        rows, N = x.shape
        max_value = torch.empty(rows, device=x.device, dtype=x.dtype)
        sorted_input = torch.empty_like(x)
        _max_sort_kernel[(rows,)](x, max_value, sorted_input, N, BLOCK_N=N)
        return max_value, sorted_input
