import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_sum_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = 0.0
    for i in range(pid * BLOCK, N, num_progs * BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        # Compute acos(x) using a rational polynomial approximation
        # that is accurate across [-1, 1].
        # Use: acos(x) = pi/2 - asin(x)
        # For asin, use the identity: asin(x) = atan(x / sqrt(1 - x^2))
        # But atan is not available. Instead, use a minimax polynomial.
        #
        # We'll use a piecewise approach:
        # For |x| <= 0.5: use Taylor series for asin (converges fast)
        # For |x| > 0.5: use acos(x) = pi - acos(-x) and reduce to |x| <= 0.5
        #   Actually: acos(x) = pi/2 - asin(x), and for x > 0.5:
        #   asin(x) = pi/2 - acos(x), so we need acos for x in [0.5, 1]
        #   Use: acos(x) = 2 * asin(sqrt((1-x)/2)) for x in [0, 1]
        #   Then sqrt((1-x)/2) is in [0, 0.5] for x in [0, 1]
        #
        # Strategy:
        #   For x >= 0: acos(x) = 2 * asin(sqrt((1-x)/2))
        #   For x < 0:  acos(x) = pi - acos(-x) = pi - 2 * asin(sqrt((1+x)/2))
        #   In both cases, the argument to asin is in [0, 0.5], where Taylor converges fast.
        #
        # asin(t) for t in [0, 0.5]: t + t^3/6 + 3t^5/40 + 5t^7/112 + 35t^9/1152
        # This converges very well for t <= 0.5.

        # Compute the argument for asin
        # For x >= 0: t = sqrt((1-x)/2)
        # For x < 0:  t = sqrt((1+x)/2)
        abs_x = tl.abs(x)
        # t_sq = (1 - abs_x) / 2
        t_sq = (1.0 - abs_x) * 0.5
        t = tl.sqrt(t_sq)
        # asin(t) via Taylor: t + t^3/6 + 3t^5/40 + 5t^7/112 + 35t^9/1152 + 63t^11/2816
        t2 = t * t
        # asin(t) = t * (1 + t2/6 + 3*t2^2/40 + 5*t2^3/112 + 35*t2^4/1152 + 63*t2^5/2816)
        asin_t = t * (1.0 + t2 * (1.0/6.0 + t2 * (3.0/40.0 + t2 * (5.0/112.0 + t2 * (35.0/1152.0 + t2 * (63.0/2816.0))))))
        # acos(x) for x >= 0: 2 * asin(t)
        # acos(x) for x < 0: pi - 2 * asin(t)
        acos_pos = 2.0 * asin_t
        acos_neg = 3.14159265358979323846 - 2.0 * asin_t
        acos_x = tl.where(x >= 0, acos_pos, acos_neg)
        total += tl.sum(acos_x)
    tl.atomic_add(OUT, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.zeros((), dtype=x.dtype, device=x.device)
        n = x.numel()
        BLOCK = 4096
        grid = (256,)
        _acos_sum_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
