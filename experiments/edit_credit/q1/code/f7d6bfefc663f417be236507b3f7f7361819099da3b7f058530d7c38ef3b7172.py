import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, Total, fill_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(Total, BLOCK)
    for i in range(pid, num_blocks, tl.num_programs(0)):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < Total
        vals = tl.load(X + offs, mask=mask, other=0.0)
        vals = tl.where(vals == 0, fill_value, vals)
        tl.store(Out + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 1024
        grid = (256,)
        _masked_fill_kernel[grid](x, out, total, self.fill_value, BLOCK=BLOCK)
        return out
