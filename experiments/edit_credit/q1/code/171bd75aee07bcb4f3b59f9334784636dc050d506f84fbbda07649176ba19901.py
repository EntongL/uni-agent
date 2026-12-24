import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, channels, height, width,
                              BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) output element.
    # out shape: (batch_size, channels)
    batch_idx = tl.program_id(0)
    chan_idx = tl.program_id(1)

    # Pointer to the start of this (batch, channel) slice: x[batch, chan, :, :]
    # x is (batch, channels, height, width), contiguous
    base = x_ptr + (batch_idx * channels + chan_idx) * height * width

    total = tl.zeros((), dtype=tl.float32)
    num_elements = height * width
    for offset in range(0, num_elements, BLOCK):
        cols = offset + tl.arange(0, BLOCK)
        mask = cols < num_elements
        vals = tl.load(base + cols, mask=mask, other=0.0)
        # hardsigmoid: clip(x + 3, 0, 6) / 6, with default alpha=0.2, beta=0.5
        # torch hardsigmoid: max(min(1, max(0, x * alpha + beta)), 0)
        # default alpha=0.2, beta=0.5 => 0.2*x + 0.5, clamped to [0, 1]
        hs = tl.minimum(tl.maximum(0.0, vals * 0.2 + 0.5), 1.0)
        total += tl.sum(hs)

    mean = total / num_elements
    out_idx = batch_idx * channels + chan_idx
    tl.store(out_ptr + out_idx, mean)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, channels), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (batch_size, channels)
        _hardsigmoid_mean_kernel[grid](x, out, channels, height, width, BLOCK=BLOCK)
        return out
