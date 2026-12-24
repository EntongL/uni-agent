import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(x_ptr, out_ptr, channels, height, width, BLOCK: tl.constexpr):
    # Each program handles one batch element and a tile of height*width
    batch = tl.program_id(0)
    tile_id = tl.program_id(1)
    hw = height * width
    # each program handles BLOCK elements of the hw dimension
    idx = tile_id * BLOCK + tl.arange(0, BLOCK)
    mask = idx < hw
    base = x_ptr + batch * channels * hw
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(channels):
        vals = tl.load(base + c * hw + idx, mask=mask, other=0.0)
        total += vals
    # nan_to_num: if result is nan, replace with 0
    total = tl.where(total == total, total, 0.0)
    tl.store(out_ptr + batch * hw + idx, total, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch_size, 1, height, width), device=x.device, dtype=torch.float32)
        BLOCK = 4096
        grid = (batch_size, triton.cdiv(hw, BLOCK))
        _sum_nan_to_num_kernel[grid](x, out, channels, height, width, BLOCK=BLOCK)
        return out
