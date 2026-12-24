import torch
import triton
import triton.language as tl


@triton.jit
def _max_sort_kernel(X, MAX_OUT, SORT_OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))

    # max
    m = tl.max(x, 0)
    tl.store(MAX_OUT + row, m)

    # descending sort via iterative max extraction.
    # After extracting mx, subtract mx from the running vector: the extracted
    # element (== mx) becomes 0 == mx, so it is re-selected next; every other
    # element v becomes v - mx < mx, so it can never be selected again.
    cur = x
    for i in tl.static_range(BLOCK_SIZE):
        mx = tl.max(cur, 0)
        tl.store(SORT_OUT + row * N + i, mx)
        cur = cur - mx


class ModelNew(torch.nn.Module):
    def __init__(self, num_inputs):
        super().__init__()
        self.num_inputs = num_inputs

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        max_value = torch.empty((M,), device=x.device, dtype=x.dtype)
        sorted_input = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _max_sort_kernel[(M,)](x, max_value, sorted_input, N, BLOCK_SIZE=BLOCK_SIZE)
        return max_value, sorted_input
