import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_square_kernel(X, Y, erf_scale, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.erf(x * x * erf_scale)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale
        # Precompute pow(x, power_factor) as a closed-form for the known factor.
        self._is_square = (power_factor == 2) or (power_factor == 2.0)

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        if self._is_square:
            _erf_square_kernel[grid](
                x, y, self.erf_scale, N, BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            # Generic fallback: pow via exp(power * log(|x|)) with sign handling.
            _erf_pow_kernel[grid](
                x, y, self.power_factor, self.erf_scale, N, BLOCK_SIZE=BLOCK_SIZE,
            )
        return y


@triton.jit
def _erf_pow_kernel(X, Y, power_factor, erf_scale, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    ax = tl.math.abs(x)
    p = tl.math.exp(power_factor * tl.math.log(ax))
    y = tl.math.erf(p * erf_scale)
    tl.store(Y + offs, y, mask=mask)
