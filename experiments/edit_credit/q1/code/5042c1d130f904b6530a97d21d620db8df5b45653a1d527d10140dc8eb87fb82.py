import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as ld


@triton.jit
def _pow_erf_kernel(X, Out, power_factor: tl.constexpr, erf_scale: tl.constexpr,
                    N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE
    for _ in range(0, (N - offs - 1) // BLOCK_SIZE + 1):
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # x^power_factor via exp(power_factor * ln|x|) * sign(x)
        ax = tl.abs(x)
        sgn = tl.where(x < 0, -1.0, 1.0)
        p = ld.exp(power_factor * ld.log(ax)) * sgn
        y = ld.erf(p * erf_scale)
        tl.store(Out + offs, y, mask=mask)
        offs += BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        _pow_erf_kernel[(256,)](
            x, out, self.power_factor, self.erf_scale, N, BLOCK_SIZE
        )
        return out
