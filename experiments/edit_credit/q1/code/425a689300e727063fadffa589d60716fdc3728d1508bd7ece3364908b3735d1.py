import torch
import triton
import triton.language as tl


@triton.jit
def _asin_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # Newton iteration solving sin(t) = x for t in [-pi/2, pi/2]
    t = 1.57079632679489661923
    for _ in tl.static_range(4):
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
        _asin_clamp_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
