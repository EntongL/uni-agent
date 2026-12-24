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
        # erf(x) = 2/sqrt(pi) * x * exp(-x^2) * erf series
        # Use Abramowitz-Stegun approximation for erf
        # tanh(2y) = 2y / (sqrt(1 + y^2) + 1)
        t = x * x
        # erf approximation via rational function
        sign = tl.where(x < 0, -1.0, 1.0)
        ax = tl.abs(x)
        a1 = 0.254829592
        a2 = -0.284496736
        a3 = 1.421413741
        a4 = -1.453152027
        a5 = 1.061405429
        p = 0.3275911
        inner = ax + p * ax * ax
        # 1 / inner
        inv = 1.0 / inner
        # polynomial
        poly = (((a5 * inv + a4) * inv + a3) * inv + a2) * inv + a1
        # erf = sign * (1 - poly * exp(-t))
        exp_term = tl.exp(-t)
        erf_val = sign * (1.0 - poly * exp_term)
        # tanh(2y) = 2y / (sqrt(1+y^2)+1)
        two_y = 2.0 * erf_val
        denom = tl.sqrt(1.0 + erf_val * erf_val) + 1.0
        tanh_val = two_y / denom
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
