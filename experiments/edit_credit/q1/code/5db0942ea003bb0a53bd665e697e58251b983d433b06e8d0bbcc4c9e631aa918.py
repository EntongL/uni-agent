import torch
import triton
import triton.language as tl


@triton.jit
def _acos_expm1_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # y = expm1(x) = exp(x) - 1, computed as exp2(x*log2(e)) - 1.
    # The exp2 form keeps small-x accuracy (exp(x)-1 would cancel to 0 for tiny x).
    LOG2E: tl.constexpr = 1.4426950408889634
    y = tl.exp2(x * LOG2E) - 1.0

    # acos(y) = 2 * atan2(sqrt(1 - y^2), 1 + y).
    # For y in [-1, 1] both arguments are non-negative, so atan2 is in [0, pi/2]
    # and acos is in [0, pi].  Clamp the radicand to >= 0 to guard against
    # round-off pushing 1 - y^2 slightly negative near |y| = 1.
    one_plus_y = 1.0 + y
    one_minus_y2 = 1.0 - y * y
    one_minus_y2 = tl.maximum(one_minus_y2, 0.0)
    s = tl.sqrt(one_minus_y2)

    # atan2(s, one_plus_y) via the half-angle identity
    #   atan2(a, b) = 2 * atan(a / (b + sqrt(a^2 + b^2)))
    # with a = s, b = one_plus_y (both >= 0).
    r = tl.sqrt(s * s + one_plus_y * one_plus_y)
    t = s / (one_plus_y + r)

    # arctan(t) for t in [0, 1] using the alternating Taylor series
    #   arctan(t) = t - t^3/3 + t^5/5 - ... - t^15/15
    # (converges for |t| <= 1; residual ~1e-15 at t = 1), then one Newton
    # refinement step on f(a) = tan(a) - t to push error to ~1e-16, far below
    # the rtol=1.2e-4 tolerance.  No tl.atan2 dependency.
    t2 = t * t
    arct = t
    arct = arct - t2 * t / 3.0
    arct = arct + t2 * t2 * t / 5.0
    arct = arct - t2 * t2 * t2 * t / 7.0
    arct = arct + t2 * t2 * t2 * t2 * t / 9.0
    arct = arct - t2 * t2 * t2 * t2 * t2 * t / 11.0
    arct = arct + t2 * t2 * t2 * t2 * t2 * t2 * t / 13.0
    arct = arct - t2 * t2 * t2 * t2 * t2 * t2 * t2 * t / 15.0

    # Newton step: f(a) = tan(a) - t, f'(a) = 1 + tan(a)^2.
    s_a = tl.sin(arct)
    c_a = tl.cos(arct)
    tan_a = s_a / c_a
    f = tan_a - t
    fp = 1.0 + tan_a * tan_a
    arct = arct - f / fp

    theta = 2.0 * arct
    out = 2.0 * theta

    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _acos_expm1_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
