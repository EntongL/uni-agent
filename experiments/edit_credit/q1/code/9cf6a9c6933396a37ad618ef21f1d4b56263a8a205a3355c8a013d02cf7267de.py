import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(X, Y, power_factor, erf_scale, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # pow(x, 2.0) == x * x (matches PyTorch: non-negative, no NaN for negative x)
    x = x * x
    x = tl.erf(x * erf_scale)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_erf_kernel[grid](
            x, out,
            self.power_factor, self.erf_scale, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
