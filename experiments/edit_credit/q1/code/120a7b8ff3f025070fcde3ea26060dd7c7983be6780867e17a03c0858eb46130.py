import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xf = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(xf, 0.0), 1.0)
    # t = sqrt((1 - x) / 2); Newton-refine to recover precision lost to
    # float32 cancellation of (1 - x) when x is close to 1.
    z = (1.0 - x) * 0.5
    t = tl.sqrt(z)
    zc = tl.maximum(z, 1.0e-30)
    t = t + 0.5 * (zc / t - t)
    t = t + 0.5 * (zc / t - t)
    t = t + 0.5 * (zc / t - t)
    t = t + 0.5 * (zc / t - t)
    t2 = t * t
    c1 = 1.0 / 6.0
    c3 = 3.0 / 40.0
    c5 = 5.0 / 112.0
    c7 = 35.0 / 1152.0
    c9 = 63.0 / 2816.0
    c11 = 231.0 / 13312.0
    poly = c1
    poly = poly + t2 * c3
    poly = poly + t2 * c5
    poly = poly + t2 * c7
    poly = poly + t2 * c9
    poly = poly + t2 * c11
    asin_t = t * (1.0 + t2 * poly)
    y = 2.0 * asin_t
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_maximum_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
