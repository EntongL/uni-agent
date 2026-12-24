import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    in_channels,
    height,
    width,
    split_size,
    fill_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = in_channels * height * width
    for off in range(0, total, BLOCK):
        idx = pid * BLOCK + off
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
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        total = in_channels * height * width
        BLOCK = 1024
        grid = (total // BLOCK,)
        _split_masked_fill_cat_kernel[grid](
            x,
            out,
            batch_size,
            in_channels,
            height,
            width,
            self.split_size,
            self.fill_value,
            BLOCK=BLOCK,
        )
        return out
