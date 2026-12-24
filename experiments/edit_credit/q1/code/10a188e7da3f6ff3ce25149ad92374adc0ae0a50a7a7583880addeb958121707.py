import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_square_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    r = tl.where(x > 0, x, tl.zeros((), dtype=x.dtype))
    y = r * r
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 4096
        total_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _relu_square_kernel[(total_blocks,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
