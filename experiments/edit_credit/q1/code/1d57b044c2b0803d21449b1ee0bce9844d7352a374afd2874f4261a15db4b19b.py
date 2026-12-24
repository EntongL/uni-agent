import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        bias = tl.load(bias_ptr + offs, mask=mask)
        # erf approximation via Abramowitz & Stegun 7.1.26
        sign = tl.where(x < 0, -1.0, 1.0)
        ax = tl.abs(x)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = t * (0.254829592
                    + t * (-0.284496736
                           + t * (1.421413741
                                  + t * (-1.453152027
                                         + t * 1.061405429))))
        erf_val = sign * (1.0 - poly * tl.exp(-ax * ax))
        out = erf_val + bias
        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, add_value, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _erf_kernel[grid](x, self.bias, out, n, BLOCK=BLOCK, num_warps=4)
        return out
