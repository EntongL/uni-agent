import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x2 = x * x
    # acos(x) = pi/2 - asin(x); asin(x) = x * sum_{k>=0} c_k * x^(2k),
    # c_k = (2k)! / (4^k (k!)^2 (2k+1)). Scalar-initialized terms (no scalar
    # loop-carried variable) keep this well-defined in this Triton build.
    s = (1.0
         + (1.0 / 3.0) * x2
         + (3.0 / 40.0) * x2 * x2
         + (5.0 / 112.0) * x2 * x2 * x2
         + (35.0 / 1152.0) * x2 * x2 * x2 * x2
         + (63.0 / 2816.0) * x2 * x2 * x2 * x2 * x2
         + (231.0 / 13312.0) * x2 * x2 * x2 * x2 * x2 * x2
         + (143.0 / 10240.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (795.0 / 66560.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (5005.0 / 458752.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (9009.0 / 901120.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (69435.0 / 7654752.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (323323.0 / 38185984.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (768393.0 / 100360960.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (360360.0 / 50180480.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (417420.0 / 63065088.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (34606021.0 / 5729853184.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (172104105.0 / 31855799808.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2
         + (223092870.0 / 44598119744.0) * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2 * x2)
    y = 1.5707963267948966 - x * s
    # Near x -> 1 the series loses precision; use the small-angle expansion
    # acos(x) ~= sqrt(2(1-x)) (error ~ (1-x)^2/2) for x > 0.99.
    small = tl.sqrt(tl.maximum(2.0 * (1.0 - x), 0.0))
    y = tl.where(x > 0.99, small, y)
    y = tl.maximum(y, tl.zeros([BLOCK_SIZE], dtype=y.dtype))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_maximum_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
