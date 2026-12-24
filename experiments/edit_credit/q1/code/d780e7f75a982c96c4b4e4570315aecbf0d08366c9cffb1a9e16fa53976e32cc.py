import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_minimum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = pi/2 - atan(x / sqrt(1 - x^2))
    t = x / tl.sqrt(tl.maximum(1.0 - x * x, 1e-12))
    # atan(t) via Newton on f(a) = tan(a) - t, tan(a) = (e^{2ia}-1)/(i(e^{2ia}+1))
    a = tl.minimum(t, 1.0)
    a = tl.maximum(a, -1.0)
    for _ in tl.static_range(8):
        e = tl.exp(2.0 * a)
        tan_a = (e - 1.0) / (e + 1.0)
        a = a - (tan_a - t) / (1.0 + tan_a * tan_a)
    acos_val = 1.5707963267948966 - a
    y = tl.minimum(acos_val, 0.5)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _acos_minimum_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
