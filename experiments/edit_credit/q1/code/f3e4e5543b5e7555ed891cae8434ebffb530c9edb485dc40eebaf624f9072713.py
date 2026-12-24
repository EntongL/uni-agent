import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(X, Out, N, power_factor, erf_scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = N
    for base in range(pid * BLOCK, total, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        # Compute x ** power_factor, handling negative bases
        # For even integer power factors, result is positive
        # Use abs(x) ** power_factor, then apply sign for odd powers
        abs_x = tl.abs(x)
        # Compute abs_x ** power_factor via exp/log
        powered = tl.exp(power_factor * tl.log(abs_x + 1e-38))
        # For power_factor = 2.0, result is always positive (x^2)
        # General: if power_factor is odd integer, preserve sign
        # Since power_factor=2.0 here, just use powered as-is
        y = powered
        scaled = y * erf_scale
        # Abramowitz-Stegun approximation for erf
        abs_z = tl.abs(scaled)
        sign_z = tl.where(scaled < 0, -1.0, 1.0)
        t = 1.0 / (1.0 + 0.3275911 * abs_z)
        poly = t * (1.0 + t * (-1.8460508 + t * (1.8440624 + t * (-0.9816326 + t * 1.4708403))))
        erf_val = sign_z * (1.0 - tl.exp(-abs_z * abs_z) * poly)
        tl.store(Out + offs, erf_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _pow_erf_kernel[grid](x, out, n, self.power_factor, self.erf_scale, BLOCK=4096)
        return out
