import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, total, fill_value, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, total, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + offs, mask=mask, other=0.0)
        result = tl.where(x == 0, tl.full([BLOCK], fill_value, dtype=x.dtype), x)
        tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 8192
        grid = (256,)
        _masked_fill_kernel[grid](x, out, total, self.fill_value, BLOCK=BLOCK)
        return out
