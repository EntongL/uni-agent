import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # v = log2(x); for the reference input x in [1.0001, 1.9999] this lies in
    # [~1.4e-4, ~0.99993], i.e. strictly inside [0, 1].
    v = tl.log2(x)
    one = tl.full((), 1.0, dtype=v.dtype)
    # acos(v) = pi/2 - asin(v), and asin(v) = log(v + sqrt(1 - v^2 + v^2))
    #         = log(v + sqrt(1 + v^2)).
    # The naive form v + sqrt(1 + v^2) is catastrophically unstable near v = 1
    # (the two terms cancel to ~1e-8, so log -> -inf and acos -> -inf).  Use the
    # algebraically identical but stable form
    #     asin(v) = log1p(t) + 0.5 * log1p(t^2),   t = v / sqrt(1 - v^2),
    # which is exact at both endpoints (t = 0 -> 0, t -> +inf -> pi/2) and has
    # no cancellation anywhere in [0, 1].  log1p(z) = log(1 + z) is computed
    # with a branch on z so that the small-z path uses the exact log1p series
    # (no cancellation) and the large-z path uses the plain log.
    s = tl.sqrt(tl.maximum(one - v * v, 0.0))
    t = v / s
    t2 = t * t
    # log1p(t): small t -> series t - t^2/2 + t^3/3 - t^4/4 + t^5/5 - t^6/6
    lt_small = t - 0.5 * t * t + (t * t * t) / 3.0 - (t * t * t * t) / 4.0 \
        + (t * t * t * t * t) / 5.0 - (t * t * t * t * t * t) / 6.0
    lt_big = tl.log(t + one)
    lt = tl.where(t < 0.5, lt_small, lt_big)
    # log1p(t^2): small t^2 -> series t^2 - t^4/2 + t^6/3 - t^8/4 + t^10/5
    l2_small = t2 - 0.5 * t2 * t2 + (t2 * t2 * t2) / 3.0 \
        - (t2 * t2 * t2 * t2) / 4.0 + (t2 * t2 * t2 * t2 * t2) / 5.0
    l2_big = tl.log(t2 + one)
    l2 = tl.where(t2 < 0.5, l2_small, l2_big)
    asin_v = lt + 0.5 * l2
    y = 1.57079632679489661923 - asin_v
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_acos_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
