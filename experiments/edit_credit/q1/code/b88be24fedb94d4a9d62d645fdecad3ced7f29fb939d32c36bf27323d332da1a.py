import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    m = tl.max(vals, axis=0)
    tl.store(out_ptr + row, m)


@triton.jit
def _roll_cat_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # output column 0 = max of the row
    if col == 0:
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
        m = tl.max(vals, axis=0)
        tl.store(out_ptr + row * (N + 1), m)
    else:
        # output col c (c in 1..N) = x[row, (c-1 - 2) mod N] = x[row, (c-3) mod N]
        src = (col - 3) % N
        val = tl.load(x_ptr + row * N + src)
        tl.store(out_ptr + row * (N + 1) + col, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, N = x.shape
        out = torch.empty((R, N + 1), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _roll_cat_kernel[(R, N + 1)](x, out, N, BLOCK=BLOCK)
        return out
