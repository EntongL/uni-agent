import torch
import triton
import triton.language as tl


@triton.jit
def _max_sort_kernel(x_ptr, max_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))

    # row-wise max
    m = tl.max(x, axis=0)
    tl.store(max_ptr + row, m)

    # descending sort via iterative max extraction
    for i in range(0, N):
        cur = tl.max(x, axis=0)
        tl.store(out_ptr + row * N + i, cur)
        # find the position of the current max and remove it
        idx = tl.argmax(x, axis=0)
        x = tl.where(offs == idx, float('-inf'), x)


class ModelNew(torch.nn.Module):
    def __init__(self, num_inputs):
        super().__init__()
        self.num_inputs = num_inputs

    def forward(self, x):
        M, N = x.shape
        max_value = torch.empty((M,), device=x.device, dtype=x.dtype)
        sorted_input = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _max_sort_kernel[(M,)](x, max_value, sorted_input, N, BLOCK_SIZE=BLOCK_SIZE)
        return max_value, sorted_input
