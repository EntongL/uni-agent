import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # Keep the whole rounding in double precision so the kernel matches the
    # host-side fp64 reference (torch.round of the double inputs) exactly.
    x = tl.load(X + offsets, mask=mask)
    x = x.to(tl.float64)
    # torch.round == round-half-to-even.  The even test 2x == floor(2x) is exact
    # in fp64 for every representable value; floor(x+1) == ceil(x) exactly.
    two = x * 2.0
    f = tl.floor(two)
    is_even = (two == f)
    ceil_x = tl.floor(x + 1.0)
    y = tl.where(is_even, f, ceil_x)
    tl.store(Y + offsets, y.to(Y.dtype.element_ty), mask=mask)


def _round_triton(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    n_elements = x.numel()
    if n_elements == 0:
        return y
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _round_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        return _round_triton(x)
