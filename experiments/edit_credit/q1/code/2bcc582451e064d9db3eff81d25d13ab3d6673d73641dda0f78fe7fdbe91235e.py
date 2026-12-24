import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_sub1_kernel(X, OUT, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < TOTAL
    x = tl.load(X + offs, mask=mask)
    result = tl.floor(x) - 1
    tl.store(OUT + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = triton.next_power_of_2(total)
        if BLOCK < 16:
            BLOCK = 16
        grid = (1,)
        _floor_sub1_kernel[grid](x, out, total, BLOCK=BLOCK)
        return out
