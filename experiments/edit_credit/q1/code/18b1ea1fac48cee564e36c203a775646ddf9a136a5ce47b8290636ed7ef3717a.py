import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(
    x_ptr, out_ptr,
    total,
    fill_value,
    BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid, total, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        result = tl.where(vals == 0, tl.full([BLOCK], fill_value, dtype=vals.dtype), vals)
        tl.store(out_ptr + idx, result, mask=mask)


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
        _split_masked_fill_cat_kernel[grid](
            x, out,
            total,
            self.fill_value,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
