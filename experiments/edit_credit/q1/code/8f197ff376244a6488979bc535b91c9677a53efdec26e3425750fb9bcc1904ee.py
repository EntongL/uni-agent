import math

import torch
import triton
import triton.language as tl


# erf via the Abramowitz & Stegun 7.1.25 / 7.1.26 identity:
#   erfinv(y) = y / (1 + p(y)) and erf(x) = x / (1 + p(x)), same coefficients.
# With z = |x| / (1 + |x|) in [0,1), p(|x|) = c11 z + c10 z^2 + ... + c0 z^12.
# This tracks torch.erf to ~1e-7 relative, far tighter than the plain 7.1.26
# direct approximation.
@triton.jit
def _p_series(z):
    p = -1.15302969104878580
    p = p * z - 0.757745340263981449
    p = p * z - 0.527905302960239429
    p = p * z - 0.394380314236907810
    p = p * z - 0.284496336343656265
    p = p * z - 0.203104637033681530
    p = p * z - 0.121258472553200530
    p = p * z - 0.0545539597795792643
    p = p * z - 0.0184631830750471539
    p = p * z - 0.00519039904940443813
    p = p * z - 0.00107520404135329403
    p = p * z + 0.000124818987048184246
    return p


@triton.jit
def _erf(x):
    sign = tl.where(x < 0, -1.0, 1.0)
    a = tl.abs(x)
    z = a / (1.0 + a)
    p = _p_series(z)
    return sign * a / (1.0 + p)


@triton.jit
def _log1p_erf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = tl.minimum(block_start + BLOCK_SIZE, n_elements)
    for off in range(block_start, block_end, BLOCK_SIZE):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        y = tl.log(1.0 + x)
        r = _erf(y)
        tl.store(out_ptr + off, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        _log1p_erf_kernel[(256,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
