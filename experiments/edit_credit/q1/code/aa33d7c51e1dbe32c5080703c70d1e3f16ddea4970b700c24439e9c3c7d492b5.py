import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_tan_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for tile in range(pid, n_elements, num_progs * BLOCK):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.log(x + 1.0)
        # High-precision argument reduction so tl.sin/tl.cos (which reduce by a
        # low-precision pi) stay accurate for arguments near pi/2 multiples.
        k = tl.floor(y * 0.63661977236758134308)
        r = y - k * 1.57079632679489661923
        s = tl.sin(r)
        c = tl.cos(r)
        y = s / c
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _log1p_tan_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
