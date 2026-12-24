import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(X, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    prod = tl.prod(x)
    # prod is a scalar; argmax over a single scalar is index 0
    tl.store(OUT, tl.cast(0, tl.int32))


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        out = torch.empty((), dtype=torch.int32, device=x.device)
        block = max(16, triton.next_power_of_2(n))
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK=block)
        return out
