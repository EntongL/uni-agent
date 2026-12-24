import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _x_mul_y_div_y_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = tl.load(Y + offs, mask=mask)
        res = x * y / y
        tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        N = x.numel()
        x = x.contiguous()
        y = y.contiguous()
        out = out.contiguous()
        BLOCK = 1024
        grid = (256,)
        _x_mul_y_div_y_kernel[grid](x, y, out, N, BLOCK=BLOCK)
        return out
