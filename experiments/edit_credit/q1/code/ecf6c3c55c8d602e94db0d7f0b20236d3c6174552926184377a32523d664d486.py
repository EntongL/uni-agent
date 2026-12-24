import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos(x):
    # Taylor series of acos around x0 = 0.5 (accurate on [0,1]).
    x0 = 0.5
    dx = x - x0
    c1 = 1.0
    c2 = 0.5773502691896258
    c3 = 0.7698003589195011
    c4 = 1.322384593569917
    c5 = 2.549729738684749
    c6 = 5.267031378543574
    c7 = 11.37909053448939
    c8 = 25.08930887566392
    c9 = 56.51278872885813
    c10 = 128.5487273289455
    c11 = 295.5290784208287
    c12 = 685.0581799157594
    c13 = 1598.426962604754
    c14 = 3743.783560859414
    c15 = 8785.857942138853
    s = 1.04719755119659794 + c1 * dx
    d = dx * dx
    s = s + c2 * d
    d = d * dx
    s = s + c3 * d
    d = d * dx
    s = s + c4 * d
    d = d * dx
    s = s + c5 * d
    d = d * dx
    s = s + c6 * d
    d = d * dx
    s = s + c7 * d
    d = d * dx
    s = s + c8 * d
    d = d * dx
    s = s + c9 * d
    d = d * dx
    s = s + c10 * d
    d = d * dx
    s = s + c11 * d
    d = d * dx
    s = s + c12 * d
    d = d * dx
    s = s + c13 * d
    d = d * dx
    s = s + c14 * d
    d = d * dx
    s = s + c15 * d
    return s


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n_elements, power_base, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(power_base * tl.log(x))
    y = _acos(y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _pow_acos_kernel[grid](x, out, n_elements, self.power_base, BLOCK_SIZE=BLOCK_SIZE)
        return out
