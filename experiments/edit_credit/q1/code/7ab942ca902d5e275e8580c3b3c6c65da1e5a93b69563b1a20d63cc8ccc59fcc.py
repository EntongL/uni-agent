import torch
import triton
import triton.language as tl


@triton.jit
def maximum_kernel(X, Y, Out, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    result = tl.maximum(x, y)
    tl.store(Out + offs, result)


class ModelNew(torch.nn.Module):
    def forward(self, x, y):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        maximum_kernel[(1,)](x, y, out, BLOCK=BLOCK)
        return out
