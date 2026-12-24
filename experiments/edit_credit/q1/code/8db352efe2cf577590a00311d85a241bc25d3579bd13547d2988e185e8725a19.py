import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = pi/2 - asin(x)
    # asin(x) via Taylor series, x in [0,1]
    x2 = x * x
    c0 = 1.0 / 6.0
    c1 = 3.0 / 40.0
    c2 = 5.0 / 112.0
    c3 = 35.0 / 1152.0
    c4 = 63.0 / 2816.0
    c5 = 231.0 / 13312.0
    c6 = 143.0 / 10240.0
    c7 = 6435.0 / 557056.0
    poly = c0
    poly = poly + x2 * c1
    poly = poly + x2 * c2
    poly = poly + x2 * c3
    poly = poly + x2 * c4
    poly = poly + x2 * c5
    poly = poly + x2 * c6
    poly = poly + x2 * c7
    asin = x * (1.0 + x2 * poly)
    y = 1.5707963267948966 - asin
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
