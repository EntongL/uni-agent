import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, FILL_VALUE, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    result = tl.where(x == 0, FILL_VALUE, x)
    tl.store(Out + offs, result)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _masked_fill_kernel[grid](x, out, self.fill_value, BLOCK=BLOCK)
        return out
