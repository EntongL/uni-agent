import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, height, width,
                             BLOCK_HW: tl.constexpr):
    # Each program handles one (batch, channel) slice: reduce over H x W
    batch_idx = tl.program_id(0)
    channel_idx = tl.program_id(1)

    base = x_ptr + (batch_idx * 64 + channel_idx) * height * width

    total = tl.zeros((), dtype=tl.float32)
    # Loop over H x W elements in tiles
    num_elements = height * width
    for off in range(0, num_elements, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < num_elements
        vals = tl.load(base + idx, mask=mask, other=0.0)
        # hardsigmoid: clip(x/6 + 0.5) to [0, 1]
        hs = tl.minimum(tl.maximum(vals / 6.0 + 0.5, 0.0), 1.0)
        total += tl.sum(hs)

    mean = total / num_elements
    out_idx = batch_idx * 64 + channel_idx
    tl.store(out_ptr + out_idx, mean)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, channels), device=x.device, dtype=torch.float32)
        BLOCK_HW = 1024
        grid = (batch_size, channels)
        _hardsigmoid_mean_kernel[grid](x, out, height, width, BLOCK_HW=BLOCK_HW)
        return out
