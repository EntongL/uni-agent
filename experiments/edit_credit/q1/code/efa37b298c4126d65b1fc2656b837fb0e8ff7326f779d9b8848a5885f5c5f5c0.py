import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(
    x_ptr,
    out_ptr,
    total,
    fill_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    val = tl.load(x_ptr + idx, mask=mask, other=0.0)
    result = tl.where(val == 0, fill_value, val)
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
        grid = ((total + BLOCK - 1) // BLOCK,)
        _split_masked_fill_cat_kernel[grid](
            x,
            out,
            total,
            self.fill_value,
            BLOCK=BLOCK,
        )
        return out
