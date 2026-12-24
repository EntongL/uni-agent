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
    x2 = x * x
    # GELU (default, exact erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    SQRT2 = 1.4142135623730951
    t = x2 / SQRT2
    e = tl.exp(-t * t)
    # Abramowitz & Stegun 7.1.26 rational approximation of erf
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    sign = tl.where(t >= 0, 1.0, -1.0)
    t_abs = tl.abs(t)
    tmp = 1.0 / (1.0 + p * t_abs)
    poly = a1 * tmp + a2 * tmp * tmp + a3 * tmp * tmp * tmp + a4 * tmp * tmp * tmp * tmp + a5 * tmp * tmp * tmp * tmp * tmp
    erf = sign * (1.0 - poly * e)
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
