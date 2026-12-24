import torch
import triton
import triton.language as tl


@triton.jit
def _max_sort_kernel(X, MAX_OUT, SORT_OUT,
                     M, N,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))

    # max
    m = tl.max(x, 0)
    tl.store(MAX_OUT + row, m)

    # descending sort via iterative max extraction
    xw = x
    for i in tl.static_range(BLOCK_SIZE):
        cur = tl.max(xw, 0)
        tl.store(SORT_OUT + row * N + i, cur)
        xw = tl.where(offs == i, float('-inf'), xw)


class ModelNew(torch.nn.Module):
    def __init__(self, num_inputs):
        super().__init__()
        self.num_inputs = num_inputs

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        max_value = torch.empty((M,), device=x.device, dtype=x.dtype)
        sorted_input = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _max_sort_kernel[(M,)](x, max_value, sorted_input, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return max_value, sorted_input
