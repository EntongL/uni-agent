import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(x_ptr, out_ptr, numel, power_factor, erf_scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = numel
    for off in range(pid * BLOCK, total, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.exp(power_factor * tl.log(x))
        y = tl.erf(y * erf_scale)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        grid = (256,)
        _pow_erf_kernel[grid](x, out, numel, self.power_factor, self.erf_scale, BLOCK=4096)
        return out
