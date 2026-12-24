import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leakyrelu_kernel(x_ptr, out_ptr, height, width, in_channels,
                          BLOCK_HW: tl.constexpr):
    batch = tl.program_id(0)
    base = x_ptr + batch * in_channels * height * width
    total = tl.zeros((1,), dtype=tl.float32)
    for c in range(in_channels):
        channel_base = base + c * height * width
        for hw_start in range(0, height * width, BLOCK_HW):
            hw_off = hw_start + tl.arange(0, BLOCK_HW)
            mask = hw_off < height * width
            vals = tl.load(channel_base + hw_off, mask=mask, other=0.0)
            total += tl.sum(vals)
    result = tl.maximum(total, 0.0) + tl.minimum(total, 0.0) * 0.01
    out_ptr + batch * height * width
    tl.store(out_ptr + batch, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        out = torch.empty((batch_size, 1, height, width), device=x.device, dtype=x.dtype)
        grid = (batch_size,)
        _sum_leakyrelu_kernel[grid](
            x, out, height, width, in_channels,
            BLOCK_HW=1024,
        )
        return out
