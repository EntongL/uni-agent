import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_square_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xsq = x * x
    # SiLU(z) = z * sigmoid(z) = z / (1 + exp(-z))
    y = xsq * tl.sigmoid(xsq)
    tl.store(y_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_square_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
