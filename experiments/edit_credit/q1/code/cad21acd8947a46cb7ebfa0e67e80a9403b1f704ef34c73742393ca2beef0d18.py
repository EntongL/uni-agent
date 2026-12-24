import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    one = tl.full((), 1.0, dtype=x.dtype)
    # Clamp to [-1, 1] so sqrt(1 - x^2) is real and acos is finite.
    xc = tl.minimum(tl.maximum(x, -one), one)
    # acos(x) = 2 * atan2(sqrt(1 - x^2), 1 + x)  (exact identity, no cancellation).
    # sqrt(1 - x^2) >= 0 and 1 + x >= 0, so atan2 returns [0, pi/2] and 2*that = [0, pi].
    one_minus_x2 = tl.maximum(one - xc * xc, tl.full((), 0.0, dtype=x.dtype))
    sqrt1mx2 = tl.sqrt(one_minus_x2)
    one_plus_x = one + xc
    a = tl.full((), 2.0, dtype=x.dtype) * tl.atan2(sqrt1mx2, one_plus_x)
    # Exact x = -1: atan2(0, 0) is 0 on some backends, but acos(-1) = pi.
    # Guard with a true select (no division, no overflow).
    a = tl.where(xc <= -one, tl.full((), 3.1415927410125732, dtype=x.dtype), a)
    # relu(acos(x)): acos(x) in [0, pi] is already non-negative; keep the relu for fidelity.
    r = tl.maximum(a, tl.full((), 0.0, dtype=x.dtype))
    tl.store(Y + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_relu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
