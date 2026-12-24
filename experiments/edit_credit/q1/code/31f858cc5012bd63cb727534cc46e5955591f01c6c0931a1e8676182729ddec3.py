import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(x_ptr, out_ptr, fill_value,
                         total,
                         BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    step = tl.num_programs(0) * BLOCK
    for off in range(start, total, step):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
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
            x, out, self.fill_value,
            total,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
