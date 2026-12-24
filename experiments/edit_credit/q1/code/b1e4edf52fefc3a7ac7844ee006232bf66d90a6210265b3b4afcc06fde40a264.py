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
    # asin(v) = atan(v / sqrt(1 - v^2)).  This is numerically stable for v in
    # [0, 1]: the ratio v / sqrt(1 - v^2) is well-conditioned (no cancellation,
    # unlike the unstable t + sqrt(t^2 + 1) arcsinh form), and atan is exact at
    # the endpoints (atan(0) = 0, atan(+inf) = pi/2).  Then acos(v) = pi/2 - asin(v).
    one = tl.full((), 1.0, dtype=v.dtype)
    s = tl.sqrt(tl.maximum(one - v * v, 0.0))
    asin_v = tl.atan(v / s)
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
