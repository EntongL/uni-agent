import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_remainder_kernel(X, Y, Out, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    mx = tl.maximum(x, y)
    # torch.remainder(mx, 2) == mx - floor(mx / 2) * 2   (matches NumPy/PyTorch, result in [0, 2))
    r = mx - tl.floor(mx / 2.0) * 2.0
    tl.store(Out + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = ((numel + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _max_remainder_kernel[grid](x, y, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
