import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)

        # Magnitude and sign (branch-free)
        ax = x * tl.where(x < 0, -1.0, 1.0)
        sgn = 1.0 - 2.0 * tl.where(ax < 0, 1.0, 0.0)

        # Abramowitz & Stegun 7.1.26: erf(x) ~= sign(x)*(1 - p(t)*exp(-x^2)),
        # t = x / (x + 0.3275911)
        p = 0.3275911
        t = ax / (ax + p)
        poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                 - 0.284496736) * t + 0.254829592) * t
        erf_val = sgn * (1.0 - poly * tl.exp(-x * x))

        # tanh(2y) = 2y / (sqrt(1 + y^2) + 1)
        denom = tl.sqrt(1.0 + erf_val * erf_val) + 1.0
        tanh_val = (2.0 * erf_val) / denom
        tl.store(out_ptr + offs, tanh_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _erf_tanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK, num_warps=4)
        return out
