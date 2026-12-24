import torch
import torch.nn as nn
import triton
import triton.language as tl

_CPP = r"""
#include <cmath>
extern "C" {
float k_pow_acos(float x, float b) {
    float p = std::pow(x, b);      // torch.pow(x, base)
    return std::acos(p);           // torch.acos
}
}
"""


@triton.jit
def _pow_acos_kernel(X, Out, N, base, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.device_callee(_CPP, "k_pow_acos", (x, base), tl.float32)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _pow_acos_kernel[grid](x, out, n, self.power_base, BLOCK=4096)
        return out
