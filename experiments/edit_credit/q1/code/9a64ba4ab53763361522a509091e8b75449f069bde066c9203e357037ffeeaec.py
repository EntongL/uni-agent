import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float("-inf"))
    m = tl.max(vals, axis=0)
    tl.store(out_ptr + row, m)


@triton.jit
def _roll_cat_kernel(x_ptr, amax_ptr, out_ptr, M, N,
                     SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    src = (cols - SHIFT) % N
    rolled = tl.load(x_ptr + row * N + src, mask=mask)
    tl.store(out_ptr + row * (N + 1) + 1 + cols, rolled, mask=mask)
    if tl.sum(mask & (cols == 0)) > 0:
        mv = tl.load(amax_ptr + row)
        tl.store(out_ptr + row * (N + 1), mv)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), dtype=x.dtype, device=x.device)
        amax = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _amax_kernel[(M,)](x, amax, M, N, BLOCK=BLOCK)
        _roll_cat_kernel[(M,)](x, amax, out, M, N, SHIFT=2, BLOCK=BLOCK)
        return out
