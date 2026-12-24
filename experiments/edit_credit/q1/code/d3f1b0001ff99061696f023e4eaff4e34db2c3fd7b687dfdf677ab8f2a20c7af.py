import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    one = tl.full([BLOCK], 1.0, tl.float32)
    two = tl.full([BLOCK], 2.0, tl.float32)
    half_pi = tl.full([BLOCK], 1.5707963267948966, tl.float32)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
        r = tl.sqrt(tl.maximum(one - xc * xc, 0.0))
        # asin(xc) = log(xc + sqrt(1 - xc^2)) / sqrt(1 - xc^2)
        asin_x = tl.log(xc + r) / r
        # acos(xc) = pi/2 - asin(xc)
        a = half_pi - asin_x
        # tanh(a) = (e^a - e^-a) / (e^a + e^-a)
        ea = tl.exp(a)
        ema = tl.exp(-a)
        y = (ea - ema) / (ea + ema)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
