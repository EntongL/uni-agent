import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n_elements, power_base, BLOCK: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    ln2 = tl.full((1,), 0.69314718055994530941723212145818, dtype=tl.float64)
    half_pi = tl.full((1,), 1.57079632679489661923132169163975, dtype=tl.float64)
    rad2deg = tl.full((1,), 57.29577951308232087679815481410517, dtype=tl.float64)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x64 = tl.load(x_ptr + idx, mask=mask).to(tl.float64)
        x64 = tl.maximum(x64, 1.0e-30)
        p = power_base.to(tl.float64)
        logv = tl.log2(x64) * ln2
        e = p * logv
        e = e - ln2 * tl.floor(e / ln2)
        y = tl.exp2(e)
        sqrt1m = tl.sqrt(tl.maximum(1.0 - y * y, 0.0))
        t = y / (sqrt1m + 1.0)
        t2 = t * t
        term = t
        s = t
        for i in tl.static_range(1, N):
            k = 2 * i + 1
            num = (2 * i - 1) * (2 * i - 1)
            den = (2 * i) * (2 * i)
            term = term * t2 * (num / den)
            s = s + term * (1.0 / k)
        acos_deg = half_pi * rad2deg - s * rad2deg
        tl.store(out_ptr + idx, acos_deg.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _pow_acos_kernel[grid](x, out, n, self.power_base, BLOCK=32, N=40)
        return out
