import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(
    x_ptr,
    out_ptr,
    num_elements,
    fill_value,
    BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    stride = num_progs * BLOCK
    offset = pid * BLOCK
    while offset < num_elements:
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < num_elements
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        vals = tl.where(vals == 0, fill_value, vals)
        tl.store(out_ptr + offs, vals, mask=mask)
        offset += stride


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        num_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _split_masked_fill_cat_kernel[grid](
            x,
            out,
            num_elements,
            self.fill_value,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
