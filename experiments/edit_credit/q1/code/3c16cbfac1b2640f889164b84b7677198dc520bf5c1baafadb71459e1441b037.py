import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_rne_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # Round-half-to-even (banker's rounding) matching torch.round / numpy rint.
    # For a finite float: r = rint(x); if |x - r| == 0.5 and r is odd, adjust by -sign(x).
    r = tl.math.rint(x)
    d = x - r
    half = (d * d == 0.25) & (r != 0) & (r % 2 != 0)
    out = tl.where(half, r - tl.math.copysign(1.0, x), r)
    # Preserve NaN (and let inf pass through rint unchanged).
    out = tl.where(x == x, out, x)

    tl.store(Y + offs, out, mask=mask)


def _round_triton(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return out
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _round_rne_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        return _round_triton(x)
