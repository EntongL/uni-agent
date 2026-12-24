import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, FILL_VALUE, TOTAL, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for tile in range(pid, TOTAL, num_progs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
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
        grid = (256,)
        _masked_fill_kernel[grid](x, out, self.fill_value, triton.cdiv(total, BLOCK), BLOCK=BLOCK)
        return out
