import torch
import triton
import triton.language as tl


@triton.jit
def _max_sort_kernel(X, OUT_MAX, OUT_SORT,
                     M, N,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = X + row * N
    valid = offs < N

    x = tl.load(base + offs, mask=valid, other=float('-inf'))
    mx = tl.max(x)
    tl.store(OUT_MAX + row, mx)

    # Iterative descending selection sort via repeated argmax over live lanes.
    # Live mask starts all-valid; each step extracts argmax (first max index),
    # writes it to OUT_SORT[row, step], then clears that lane from live.
    live = valid  # boolean vector BLOCK_SIZE
    onehot_zero = (offs == 0)  # helper not used; keep argmax path
    for step in tl.range(0, N):
        cand = tl.where(live, x, float('-inf'))
        am = tl.argmax(cand, 0, tie_break_left=True)
        # value at am
        vsel = tl.sum(tl.where(offs == am, x, 0.0))
        tl.store(OUT_SORT + row * N + step, vsel)
        # clear lane am from live
        live = live & (offs != am)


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
