import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_sub_kernel(X, Out, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    vals = tl.load(X + idx)
    res = tl.floor(vals) - 1
    tl.store(Out + idx, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = triton.next_power_of_2(n)
        _floor_sub_kernel[(1,)](x, out, BLOCK=block)
        return out
