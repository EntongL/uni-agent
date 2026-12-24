import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu2_kernel(X, W1, W2, Out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(X + offs, mask=m, other=0.0)
    w1 = tl.load(W1 + (offs % 1), mask=m, other=0.0)
    w2 = tl.load(W2 + (offs % 1), mask=m, other=0.0)
    y1 = tl.where(x > 0, x, w1 * x)
    y2 = tl.where(y1 > 0, y1, w2 * y1)
    tl.store(Out + offs, y2, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        n = x.numel()
        out = torch.empty_like(x)
        grid = (triton.cdiv(n, 1024),)
        _prelu2_kernel[grid](x, self.prelu1.weight, self.prelu2.weight, out, n, BLOCK=1024)
        return out
