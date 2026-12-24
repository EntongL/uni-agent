import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    x2 = x * x                       # fp32, matches golden torch.pow(x, 2)
    # GELU (default, exact erf form): 0.5 * x2 * (1 + erf(x2 / sqrt(2)))
    SQRT2 = 1.4142135623730951
    z = x2 / SQRT2
    erf = tl.erf(z)
    gelu = 0.5 * x2 * (1.0 + erf)
    tl.store(out_ptr + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
