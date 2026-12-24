import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_expm1_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=block_mask)
    xc = tl.ceil(x)
    # expm1(xc) = exp(xc) - 1.0 ; xc is integer-valued after ceil
    res = tl.exp(xc) - 1.0
    tl.store(Y + block_offs, res, mask=block_mask)


def _ceil_expm1_launch(x, BLOCK_SIZE):
    X = x.reshape(-1)
    n_elements = X.numel()
    Y = torch.empty_like(X)
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _ceil_expm1_kernel[grid](X, Y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return Y.reshape(x.shape)


def _pick_block_size(n_elements):
    BLOCK_SIZE = 32
    while BLOCK_SIZE < n_elements and BLOCK_SIZE < 1024:
        BLOCK_SIZE *= 2
    return BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tuple(tensor_shape)

    def forward(self, x):
        return _ceil_expm1_launch(x, _pick_block_size(x.numel()))
