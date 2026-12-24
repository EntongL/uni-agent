import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_maximum_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    xc = tl.ceil(x)
    res = tl.maximum(xc, 0.5)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        y = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ceil_maximum_kernel[grid](x_flat, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)
