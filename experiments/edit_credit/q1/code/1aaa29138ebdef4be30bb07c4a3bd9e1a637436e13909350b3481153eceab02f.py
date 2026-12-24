import torch
import triton
import triton.language as tl


@triton.jit
def _max_sinc_kernel(X, Out, a_val, numel, BLOCK: tl.constexpr):
    for i in range(0, numel, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(X + offs, mask=mask)
        x = tl.maximum(x, a_val)
        pi = 3.141592653589793
        arg = pi * x
        out = tl.where(x == 0, 1.0, tl.sin(arg) / arg)
        tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a_val = float(a)

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        _max_sinc_kernel[(1,)](x, out, self.a_val, numel, BLOCK=256)
        return out
