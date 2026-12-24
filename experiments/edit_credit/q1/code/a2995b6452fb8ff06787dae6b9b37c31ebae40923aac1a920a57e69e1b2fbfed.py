import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # Abramowitz & Stegun 7.1.26 polynomial approximation of erf
        a1 = 0.254829592
        a2 = -0.284496736
        a3 = 1.421413741
        a4 = -1.453152027
        a5 = 1.061405429
        p = 0.3275911
        ax = tl.abs(x)
        t = 1.0 / (1.0 + p * ax)
        y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * tl.exp(-(ax * ax))
        e = tl.where(x < 0, -y, y)
        e2 = tl.exp(-2.0 * e * e)
        z = (1.0 - e2) / (1.0 + e2)
        tl.store(out_ptr + offs, z, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (256,)
        _erf_tanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK, num_warps=4)
        return out
