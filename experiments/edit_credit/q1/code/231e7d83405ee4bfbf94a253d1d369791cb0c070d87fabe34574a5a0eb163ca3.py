import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_amax_kernel(x_ptr, out_ptr, num_channels, height, width,
                       BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    base = (batch * num_channels + channel) * height * width
    row_max = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, height * width, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < height * width
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)
        row_max = tl.maximum(row_max, tl.max(vals))
    out_offs = batch * num_channels + channel
    tl.store(out_ptr + out_offs, row_max)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        batch, num_channels, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)
        per_channel = torch.empty((batch, num_channels), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (batch, num_channels)
        _relu_amax_kernel[grid](x, per_channel, num_channels, height, width,
                                BLOCK=BLOCK)
        out.copy_(per_channel.view(batch, num_channels, 1, 1).expand(batch, num_channels, height, width))
        return out
