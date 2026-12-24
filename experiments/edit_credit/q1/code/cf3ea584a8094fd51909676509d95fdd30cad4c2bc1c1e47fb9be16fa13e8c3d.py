import torch
import triton
import triton.language as tl


@triton.jit
def _asin_series(t):
    # asin(t) Taylor about 0, t small. Horner on even powers.
    # asin(t) = t * S, S = sum_{k>=0} C_k t^(2k)
    x2 = t * t
    S = (
        1.0
        + x2
        * (1.0 / 6.0
           + x2
           * (3.0 / 40.0
              + x2
              * (5.0 / 112.0
                 + x2
                 * (35.0 / 1152.0
                    + x2
                    * (63.0 / 2816.0
                       + x2
                       * (231.0 / 13312.0
                          + x2
                          * (143.0 / 10240.0
                             + x2
                             * (6435.0 / 557056.0))))))))
    )
    return t * S


@triton.jit
def _asin_kernel(x):
    # asin of x in [-1,1], computed in fp64 via quadrant reduction.
    s = tl.where(x < 0, -1.0, 1.0)
    a = tl.abs(x)
    small = a < 0.70710678118654752440084436210484903928483593768847
    # reduced argument t in [0, ~0.7071]; S = sqrt((1-a^2)/2), R = (a+S)/sqrt(2)
    S = tl.sqrt((1.0 - a * a) * 0.5)
    R = (a + S) * 0.70710678118654752440084436210484903928483593768847
    as_small = _asin_series(R)
    as_large = tl.math.atan2(a, S)
    asin_small = tl.where(small, as_small, tl.pi * 0.5 - as_large)
    return s * asin_small


@triton.jit
def _acos_clamp_min_kernel(X, Y, MINV, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < tl.num_programs(0) * BLOCK_SIZE  # guard (always true for exact cdiv grid)
    xc = tl.load(X + offs, mask=m, other=0.0)
    x64 = xc.to(tl.float64)
    a = tl.pi - _asin_kernel(x64)  # acos(x)
    out = tl.maximum(a, MINV)
    tl.store(Y + offs, out.to(Y.dtype.element_ty), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        y = torch.empty_like(x)
        minv = float(self.min_value)
        _acos_clamp_min_kernel[grid](x, y, minv, BLOCK_SIZE=BLOCK_SIZE)
        return y
