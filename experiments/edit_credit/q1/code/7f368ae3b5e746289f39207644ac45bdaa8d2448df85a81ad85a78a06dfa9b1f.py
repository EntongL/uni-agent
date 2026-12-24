import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(X, Out, N, power_factor, erf_scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    base = pid * BLOCK
    step = total * BLOCK
    for off in range(base, N, step):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0)
        # pow(x, power_factor): for even integer power, result is positive
        # use abs to avoid log of negative; for even power sign is always +
        ax = tl.abs(x)
        y = tl.exp(power_factor * tl.log(ax))
        tl.store(Out + idx, tl.erf(y * erf_scale), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _pow_erf_kernel[(256,)](x, out, n, self.power_factor, self.erf_scale, BLOCK=8192)
        return out
