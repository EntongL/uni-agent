import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(x_ptr, out_ptr, height, width,
                            BLOCK: tl.constexpr):
    # x shape: (batch, channels, height, width)
    # sum over dim=1 (channels), keepdim=True -> (batch, 1, height, width)
    # each program handles one batch element, one tile of height*width
    b = tl.program_id(0)
    tile_id = tl.program_id(1)
    hw = height * width
    idx = tile_id * BLOCK + tl.arange(0, BLOCK)
    mask = idx < hw
    # sum over channels (3)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(3):
        base = x_ptr + (b * 3 + c) * hw
        vals = tl.load(base + idx, mask=mask, other=0.0)
        total += vals
    # nan_to_num element-wise: nan -> 0, +inf -> max, -inf -> -min
    max_f = 3.4028234663852886e38
    min_f = -3.4028234663852886e38
    total = tl.where(total != total, 0.0, total)
    total = tl.where(total == float('inf'), max_f, total)
    total = tl.where(total == float('-inf'), min_f, total)
    out_base = out_ptr + b * hw
    tl.store(out_base + idx, total, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty(batch_size, 1, height, width, device=x.device, dtype=torch.float32)
        BLOCK = 1024
        hw = height * width
        num_tiles = tl.cdiv(hw, BLOCK)
        grid = (batch_size, num_tiles)
        _sum_nan_to_num_kernel[grid](x, out, height, width, BLOCK=BLOCK)
        return out
