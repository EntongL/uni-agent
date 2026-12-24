import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_softplus_kernel(X, Out, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    lx = tl.log2(x)
    # softplus: log(1 + exp(lx)), stable form
    res = tl.log(1 + tl.exp(lx))
    tl.store(Out + offs, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        _log2_softplus_kernel[(1,)](x, out, BLOCK=BLOCK)
        return out
