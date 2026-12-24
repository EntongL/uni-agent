import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(x_ptr, out_ptr, height, width, BLOCK: tl.constexpr):
    # each program handles one (batch, channel) slice
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + (b * 3 + c) * height * width
    total = tl.zeros((), dtype=tl.float32)
    for off in range(0, height * width, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < height * width
        vals = tl.load(base + idx, mask=mask, other=0.0)
        # replace nan with 0 before summing so a single nan does not poison the sum
        vals = tl.where(tl.isnan(vals), 0.0, vals)
        total += tl.sum(vals)
    # nan_to_num: if total is nan -> 0, +inf -> max, -inf -> -min
    total = tl.where(tl.isnan(total), 0.0, total)
    total = tl.where(total == float('inf'), 1.7976931348623157e308, total)
    total = tl.where(total == float('-inf'), -1.7976931348623157e308, total)
    tl.store(out_ptr + b, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty(batch_size, 1, device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (batch_size, channels)
        _sum_nan_to_num_kernel[grid](x, out, height, width, BLOCK=BLOCK)
        return out
