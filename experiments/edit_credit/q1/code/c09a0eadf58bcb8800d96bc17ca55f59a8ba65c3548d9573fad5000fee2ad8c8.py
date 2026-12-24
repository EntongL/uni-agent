import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(x_ptr, out_ptr, channels, height, width, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    base = x_ptr + batch * channels * height * width
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(channels):
        offset = c * height * width
        for i in range(0, height * width, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            mask = idx < height * width
            vals = tl.load(base + offset + idx, mask=mask, other=0.0)
            total += vals
    result = tl.sum(total, axis=0)
    # nan_to_num: if result is nan (result != result), replace with 0
    result = tl.where(result == result, result, 0.0)
    tl.store(out_ptr + batch, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, 1), device=x.device, dtype=torch.float32)
        BLOCK = 4096
        grid = (batch_size,)
        _sum_nan_to_num_kernel[grid](x, out, channels, height, width, BLOCK=BLOCK)
        return out
