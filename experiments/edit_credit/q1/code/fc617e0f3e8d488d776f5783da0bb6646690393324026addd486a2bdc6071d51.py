import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_gelu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)

    # fp32 cos via range reduction to [-pi/4, pi/4] and a Taylor series.
    # cos(x) = cos(r) for even q, -sin(r) for odd q, where r = x - q*pi/2.
    q = tl.math.floor(x * 0.63661977236758134 + 0.5)
    r = x - q * 1.5707963267948966
    r2 = r * r
    cr = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0)))
    sr = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0)))
    c = tl.where((q & 1) == 0, cr, -sr)

    # gelu exact: 0.5 * c * (1 + erf(c / sqrt(2)))
    y = 0.5 * c * (1.0 + tl.math.erf(c * 0.7071067811865476))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _cos_gelu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
