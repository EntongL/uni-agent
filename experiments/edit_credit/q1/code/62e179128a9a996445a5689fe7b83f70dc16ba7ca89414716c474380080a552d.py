import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_square_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    sq = x * x
    # SiLU(sq) = sq * sigmoid(sq) = sq / (1 + exp(-sq))
    y = sq * tl.sigmoid(sq)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_square_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
