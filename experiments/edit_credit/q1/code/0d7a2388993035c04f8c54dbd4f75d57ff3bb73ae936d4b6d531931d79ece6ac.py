import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan_series(t):
    # atan(t) for |t| < 1 via Maclaurin series
    t2 = t * t
    term = t
    s = t
    for _ in range(14):
        term = -term * t2
        s = s + term
    return s


@triton.jit
def _acos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        x = tl.where(x > 1.0, 1.0, x)
        x = tl.where(x < -1.0, -1.0, x)
        # acos(x) = pi/2 - asin(x); asin(x)=atan(x/sqrt(1-x^2))
        r2 = 1.0 - x * x
        r2 = tl.where(r2 < 0.0, 0.0, r2)
        r = tl.sqrt(r2)
        t = x / r
        sgn = tl.where(t < 0.0, -1.0, 1.0)
        at = _atan_series(tl.abs(t))
        asin = sgn * at
        a = 1.5707963267948966 - asin
        # tanh(a) = (1 - e^(-2a)) / (1 + e^(-2a)), stable for a >= 0
        e = tl.exp(-2.0 * a)
        y = (1.0 - e) / (1.0 + e)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _acos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
