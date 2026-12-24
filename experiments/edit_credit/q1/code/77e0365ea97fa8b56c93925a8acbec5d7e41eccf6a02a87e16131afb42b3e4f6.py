import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, N, FillValue, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    stride = nprog * BLOCK
    for off in range(pid * BLOCK, N, stride):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = tl.where(x == 0, FillValue, x)
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 4096
        grid = (256,)
        _masked_fill_kernel[grid](x, out, n, self.fill_value, BLOCK=block)
        return out
