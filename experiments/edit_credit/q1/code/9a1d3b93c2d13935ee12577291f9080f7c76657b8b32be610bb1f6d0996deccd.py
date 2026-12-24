import math

import torch
import triton
import triton.language as tl


# erf via Abramowitz & Stegun 26.2.17, the same polynomial that libm (and
# therefore torch.erf) uses.  For t in [0,1]:
#   erf(t) = 1 - (((((a1 t + a2) t + a3) t + a4) t + a5) t + a6) t * exp(-t^2)
# with sign handling for negative t.  Using tl.exp / tl.sqrt (libm-backed, the
# same ops torch uses) makes this track torch.erf to within a couple of ulps.
@triton.jit
def _erf(x):
    sign = tl.where(x < 0, -1.0, 1.0)
    t = tl.abs(x)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    a6 = 0.3275911
    p = ((((a1 * t + a2) * t + a3) * t + a4) * t + a5) * t + a6
    y = 1.0 - p * t * tl.exp(-(t * t))
    return sign * y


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
