import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = 2 * asin(sqrt((1-x)/2))
    # asin Taylor: y + y^3/6 + 3y^5/40 + 5y^7/112 + 35y^9/1152
    #             + 63y^11/2816 + 231y^13/13312 + 143y^15/10240
    y2 = (1.0 - x) * 0.5
    y = tl.sqrt(y2)
    y3 = y * y2
    y5 = y3 * y2
    y7 = y5 * y2
    y9 = y7 * y2
    y11 = y9 * y2
    y13 = y11 * y2
    y15 = y13 * y2
    asin_y = (
        y
        + y3 * (1.0 / 6.0)
        + y5 * (3.0 / 40.0)
        + y7 * (5.0 / 112.0)
        + y9 * (35.0 / 1152.0)
        + y11 * (63.0 / 2816.0)
        + y13 * (231.0 / 13312.0)
        + y15 * (143.0 / 10240.0)
    )
    a = 2.0 * asin_y
    result = tl.maximum(a, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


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
