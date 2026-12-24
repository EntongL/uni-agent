import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n_elements, power_base, BLOCK: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.exp(power_base * tl.log(x))
        y = tl.minimum(y, 1.0)
        one = tl.full((BLOCK,), 1.0, dtype=tl.float32)
        sqrt1m = tl.sqrt(tl.maximum(one - y * y, 0.0))
        t = y / (sqrt1m + one)
        t2 = t * t
        term = t
        s = t
        for i in tl.static_range(1, N):
            k = 2 * i + 1
            num = (2 * i - 1) * (2 * i - 1)
            den = (2 * i) * (2 * i)
            term = term * t2 * (num / den)
            s = s + term * (1.0 / k)
        acos_y = 1.5707963267948966 - s
        tl.store(out_ptr + idx, acos_y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _pow_acos_kernel[grid](x, out, n, self.power_base, BLOCK=128, N=14)
        return out
