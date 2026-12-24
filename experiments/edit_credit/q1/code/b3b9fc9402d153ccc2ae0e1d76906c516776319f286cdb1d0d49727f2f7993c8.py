import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_max_kernel(X, Y, Out, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    xv = tl.load(X + offs, mask=mask)
    yv = tl.load(Y + offs, mask=mask)
    sig = tl.sigmoid(yv)
    res = tl.maximum(xv, sig)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _sigmoid_max_kernel[(grid,)](x, y, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
