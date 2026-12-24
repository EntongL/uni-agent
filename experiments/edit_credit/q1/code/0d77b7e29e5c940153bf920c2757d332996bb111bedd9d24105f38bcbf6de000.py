import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(x_ptr, out_ptr, total, fill_value,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for tile in range(pid, total, num_progs * BLOCK):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + offs, mask=mask)
        result = tl.where(vals == 0, tl.full([BLOCK], fill_value, dtype=vals.dtype), vals)
        tl.store(out_ptr + offs, result, mask=mask)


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
        _masked_fill_kernel[grid](
            x, out, total, self.fill_value,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
