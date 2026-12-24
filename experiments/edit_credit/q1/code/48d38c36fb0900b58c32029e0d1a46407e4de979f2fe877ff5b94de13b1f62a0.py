import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    sq = x * x
    # GELU exact: 0.5 * sq * (1 + erf(sq / sqrt(2)))
    SQRT2 = tl.sqrt(2.0)
    z = sq / SQRT2
    # erf via tanh approximation-free exact: use exp for stability
    # Use the standard erf approx: erf(z) ~ tanh(sqrt(2/pi)*z*(1 + 0.044715*z^2))
    # Use higher-precision erf approximation (Abramowitz-Stegun 7.1.26)
    sign = tl.where(z < 0, -1.0, 1.0)
    az = tl.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    poly = t * (0.254829592
                + t * (-0.284496338
                       + t * (1.421413741
                              + t * (-1.453152027
                                     + t * 1.061405429))))
    erf = sign * (1.0 - poly * tl.exp(-az * az))
    gelu = 0.5 * sq * (1.0 + erf)
    tl.store(Y + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
