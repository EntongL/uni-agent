import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, 0.0), 6.0)
    result = tl.logical_and(x > 0, y > 0)
    tl.store(out_ptr + offs, result.to(out_ptr.dtype.element_ty), mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = _next_pow2(N)
        _relu6_logical_and_kernel[(1,)](x, y, out, N, BLOCK=BLOCK)
        return out
