import torch
import triton
import triton.language as tl


@triton.jit
def _roll_cat_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N

    # max of the row
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    m = tl.max(vals, axis=0)
    tl.store(out_ptr + row * (N + 1), m)

    # rolled part: out col c (1..N) = x[row, (c-1-2) mod N]
    # write into out columns 1..N
    src = (cols - 2) % N  # for out col c = cols+1, source = (cols+1-1-2) mod N = (cols-2) mod N
    rolled = tl.load(x_ptr + row * N + src, mask=mask, other=0.0)
    tl.store(out_ptr + row * (N + 1) + 1 + cols, rolled, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, N = x.shape
        out = torch.empty((R, N + 1), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _roll_cat_kernel[(R,)](x, out, N, BLOCK=BLOCK)
        return out
