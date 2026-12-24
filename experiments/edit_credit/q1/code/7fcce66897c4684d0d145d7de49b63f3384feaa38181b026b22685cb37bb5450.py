import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    xf = tl.load(X + offsets, mask=mask)
    xf = xf.to(tl.float32)
    # Nearest integer via the default float path (round-to-nearest-even of the
    # value), then resolve any exact-half case by integer parity of the integer
    # part so the tie goes to the EVEN neighbour (torch.round / np.round).
    f = tl.floor(xf)
    frac = xf - f
    is_half = frac == 0.5
    ifrac = f.to(tl.int64)
    is_even = (ifrac % 2) == 0
    y = tl.where(is_half, tl.where(is_even, f, f + 1.0), tl.round(xf))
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
