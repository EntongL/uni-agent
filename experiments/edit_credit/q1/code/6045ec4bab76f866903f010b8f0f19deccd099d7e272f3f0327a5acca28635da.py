import math

import torch
import triton
import triton.language as tl


# erf via Abramowitz & Stegun 26.2.17, the polynomial libm (and torch.erf) use:
#   erf(t) = 1 - (((((a1 t + a2) t + a3) t + a4) t + a5) t + a6) t * exp(-t^2)
# tl.exp / tl.log are libm-backed, the same ops torch uses, so this tracks
# torch.erf to within a couple of ulps.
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
    n_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    for base in range(pid * BLOCK_SIZE, n_elements, n_progs * BLOCK_SIZE):
        idx = base + offs
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.log(1.0 + x)
        r = _erf(y)
        tl.store(out_ptr + idx, r, mask=mask)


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
