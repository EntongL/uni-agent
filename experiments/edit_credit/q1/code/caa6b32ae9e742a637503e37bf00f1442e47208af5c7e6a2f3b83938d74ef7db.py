import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_amax_kernel(x_ptr, out_ptr, num_channels, height, width,
                       BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    # Compute per-batch amax over all channels of relu(x)
    batch_max = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for channel in range(0, num_channels):
        base = (batch * num_channels + channel) * height * width
        for start in range(0, height * width, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < height * width
            vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
            vals = tl.maximum(vals, 0.0)
            batch_max = tl.maximum(batch_max, tl.max(vals))
    # Write the constant batch_max across the [1, height, width] output slice
    out_base = batch * height * width
    for start in range(0, height * width, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < height * width
        tl.store(out_ptr + out_base + offs, tl.full((BLOCK,), batch_max,
                                                    dtype=x_ptr.dtype.element_ty),
                 mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        batch, num_channels, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (batch,)
        _relu_amax_kernel[grid](x, out, num_channels, height, width,
                                BLOCK=BLOCK)
        return out
