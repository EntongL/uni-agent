import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_square_flat_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0.0)
    xr = tl.where(x > 0.0, x, 0.0)
    y = xr * xr
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_square_flat_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    batch_size = 16
    height = 256
    width = 256
    x = torch.randn(batch_size, height, width)
    return [x]


def get_init_inputs():
    return []
