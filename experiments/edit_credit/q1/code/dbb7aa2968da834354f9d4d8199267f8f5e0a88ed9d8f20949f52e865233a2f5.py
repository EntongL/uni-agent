import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_remainder_kernel(XP, YP, OP, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(XP + offs, mask=mask)
    y = tl.load(YP + offs, mask=mask)
    mx = tl.maximum(x, y)
    # remainder(mx, 2) -> elementwise: even -> 0, odd -> 1 (matches torch.remainder sign semantics for divisor 2)
    res = mx - 2 * tl.floor(mx / 2.0)
    tl.store(OP + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        N = out.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _maximum_remainder_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
