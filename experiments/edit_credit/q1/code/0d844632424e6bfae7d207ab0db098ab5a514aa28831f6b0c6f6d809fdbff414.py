import torch
import triton
import triton.language as tl


@triton.jit
def _max_sinc_kernel(X, Out, a, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < X.numel()
    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(x, a)
    # torch.sinc(x) = sin(pi*x)/(pi*x), sinc(0)=1
    pi = 3.141592653589793
    arg = pi * x
    out = tl.where(x == 0, 1.0, tl.sin(arg) / arg)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = triton.next_power_of_2(numel)
        _max_sinc_kernel[(1,)](x, out, self.a, BLOCK=BLOCK)
        return out
