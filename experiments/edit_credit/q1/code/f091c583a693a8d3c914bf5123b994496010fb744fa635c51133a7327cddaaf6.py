import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_div_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, N, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = tl.load(Y + offs, mask=mask)
        out = x * y / y
        tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n = x.numel()
        x = x.reshape(-1)
        y = y.reshape(-1)
        out = out.reshape(-1)
        BLOCK = 256
        grid = (256,)
        _mul_div_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out.reshape(x.shape)
