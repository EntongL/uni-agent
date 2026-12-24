import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, M, N,
                 SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    src = (cols - SHIFT) % N
    rolled = tl.load(x_ptr + row * N + src, mask=mask)
    tl.store(out_ptr + row * (N + 1) + 1 + cols, rolled, mask=mask)


@triton.jit
def _amax_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float("-inf"))
    m = tl.max(vals, axis=0)
    tl.store(out_ptr + row * (N + 1), m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _roll_kernel[(M,)](x, out, M, N, SHIFT=0, BLOCK=BLOCK)
        _amax_kernel[(M,)](x, out, M, N, BLOCK=BLOCK)
        return out
