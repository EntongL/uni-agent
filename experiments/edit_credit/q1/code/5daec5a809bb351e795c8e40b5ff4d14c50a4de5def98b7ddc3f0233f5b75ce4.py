import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(x_ptr, out_ptr, fill_value, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, total, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + offs, mask=mask)
        result = tl.where(vals == 0, fill_value, vals)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 4096
        grid = (256,)
        _masked_fill_kernel[grid](
            x, out, self.fill_value, total,
            BLOCK=BLOCK, num_warps=8,
        )
        return out
