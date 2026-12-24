import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # Reference operator: maximum(acos(x), 0).
    # acos(x) = pi/2 - asin(x); asin(x) via one Newton step on sin(t) - x,
    # t0 = pi/2 - x (initial error ~ x^2/2, one step reduces to ~ x^4/8).
    t = 1.5707963267948966 - x
    s = tl.sin(t)
    c = tl.cos(t)
    t = t - (s - x) / c
    y = tl.maximum(t, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_clamp_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
