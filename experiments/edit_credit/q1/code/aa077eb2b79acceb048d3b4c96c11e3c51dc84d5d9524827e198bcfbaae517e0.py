import torch
import triton
import triton.language as tl


# acos via asin: acos(x) = pi/2 - asin(x).
# asin(t) for t in [0,0.5]: asin(t) = t * P(t^2), P deg-7 minimax fit (err ~1e-10).
# For |x|>0.5 reduce: asin(x) = sign(x) * (pi/2 - 2*asin(sqrt((1-|x|)/2))).
@triton.jit
def _asin_impl(x):
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    use_red = ax > 0.5
    s = tl.sqrt(tl.maximum(0.0, (1.0 - ax) * 0.5))
    axr = tl.where(use_red, s, ax)
    z = axr * axr
    r = 0.033788044278722645
    r = r * z + 0.008188991615040386
    r = r * z + 0.02439839772515057
    r = r * z + 0.030142328503675483
    r = r * z + 0.04465794304401503
    r = r * z + 0.0749995399443915
    r = r * z + 0.16666667195119428
    r = r * z + 0.9999999999901511
    asin_r = axr * r
    PI2 = 1.5707963267948966
    base = tl.where(use_red, PI2 - 2.0 * asin_r, asin_r)
    return sign * base


@triton.jit
def _acos_clamp_min_kernel(X, Y, MIN_VAL, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(x, -1.0)
    x = tl.minimum(x, 1.0)
    PI2 = 1.5707963267948966
    r = PI2 - _asin_impl(x)
    r = tl.maximum(r, MIN_VAL)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
