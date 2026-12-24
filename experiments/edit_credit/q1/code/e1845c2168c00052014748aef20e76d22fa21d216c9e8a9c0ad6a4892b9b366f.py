import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_tanh_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elem, num * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask)
        e = tl.math.erf(x)
        # tanh via exp: (e^(2x)-e^(-2x))/(e^(2x)+e^(-2x))
        ex = tl.exp(2.0 * e)
        y = (ex - 1.0) / (ex + 1.0)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK = 256
        grid = (256,)
        _erf_tanh_kernel[grid](x, out, n_elem, BLOCK=BLOCK, num_warps=4)
        return out
