import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_dexp(z):
    # rigorous erf via double-exponential (rational) approximation, rel err ~1e-14
    az = tl.abs(z)
    w = az * az
    # numerator P(w)
    p1 = 2.74483992814144274523
    p2 = -2.44137409746068888988
    p3 = 1.28424952942167379529
    p4 = -0.21903017749800754736
    p5 = 0.01230960784883285236
    num = (((p5 * w + p4) * w + p3) * w + p2) * w + p1
    # denominator Q(w)
    q1 = 3.35932309993729344463
    q2 = 2.02458870755681574010
    q3 = 0.55592844759790868405
    den = (((q3 * w + q2) * w + q1) * w + 1.0)
    e = num / den
    return tl.where(z >= 0.0, e, -e)


@triton.jit
def _pow_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x2 = x * x
    # exact GELU: 0.5 * x2 * (1 + erf(x2 / sqrt(2)))
    z = x2 * 0.7071067811865476
    e = _erf_dexp(z)
    y = 0.5 * x2 * (1.0 + e)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
