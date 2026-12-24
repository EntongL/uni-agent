import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # clamp input to valid acos domain
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # acos(x) = pi/2 - asin(x); compute asin via Newton on g(y)=sin(y)-xc
    y = xc
    for _ in tl.static_range(8):
        s = tl.sin(y)
        c = tl.cos(y)
        y = y - (s - xc) / c
    # acos = pi/2 - asin, then clamp to >= 0
    y = 1.5707963267948966 - y
    y = tl.maximum(y, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _acos_clamp_kernel[grid](x, out, n, BLOCK=block)
        return out
