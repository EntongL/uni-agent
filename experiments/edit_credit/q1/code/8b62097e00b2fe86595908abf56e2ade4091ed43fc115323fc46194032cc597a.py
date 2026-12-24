import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(X, Out, N, power_factor, erf_scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    if power_factor == 2.0:
        y = x * x
    else:
        y = tl.exp(power_factor * tl.log(tl.abs(x)))
    y = tl.erf(y * erf_scale)
    tl.store(Out + offs, y, mask=mask)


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
        _pow_erf_kernel[grid](
            x, out, n, self.power_factor, self.erf_scale,
            BLOCK=4096,
        )
        return out
