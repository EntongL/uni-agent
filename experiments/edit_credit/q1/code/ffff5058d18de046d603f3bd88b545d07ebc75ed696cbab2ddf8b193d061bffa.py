import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_logsumexp_kernel(X, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    vals = tl.load(X + base + offs)
    # Compute acos(x) using a piecewise approach:
    # For x >= 0: acos(x) = 2 * asin(sqrt((1-x)/2)), asin via Taylor (arg in [0, 0.707])
    # For x < 0: acos(x) = pi - acos(-x), so compute acos(-x) where -x > 0
    # This keeps the asin argument in [0, sqrt(0.5)] ~ [0, 0.707] where Taylor converges fast
    x_abs = tl.abs(vals)
    # y = sqrt((1 - x_abs) / 2), in [0, sqrt(0.5)]
    y2 = (1.0 - x_abs) * 0.5
    y = tl.sqrt(y2)
    y3 = y * y2
    y5 = y3 * y2
    y7 = y5 * y2
    y9 = y7 * y2
    y11 = y9 * y2
    y13 = y11 * y2
    # asin(y) Taylor: y + y^3/6 + 3y^5/40 + 5y^7/112 + 35y^9/1152 + 63y^11/2816 + 231y^13/13312
    asin_y = y + y3 / 6.0 + 3.0 * y5 / 40.0 + 5.0 * y7 / 112.0 + 35.0 * y9 / 1152.0 + 63.0 * y11 / 2816.0 + 231.0 * y13 / 13312.0
    acos_pos = 2.0 * asin_y  # acos for non-negative input
    # For negative x: acos(x) = pi - acos(-x)
    pi = 3.141592653589793
    acos_val = tl.where(vals >= 0, acos_pos, pi - acos_pos)
    m = tl.max(acos_val)
    exp_vals = tl.exp(acos_val - m)
    result = m + tl.log(tl.sum(exp_vals))
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        n = x.shape[1]
        _acos_logsumexp_kernel[(x.shape[0],)](x, out, n, BLOCK=n)
        return out
