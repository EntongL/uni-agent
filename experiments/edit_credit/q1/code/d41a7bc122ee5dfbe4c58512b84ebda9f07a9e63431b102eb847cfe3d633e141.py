import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, channels, hw, BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) slice: reduce over hw elements
    batch_idx = tl.program_id(0)
    chan_idx = tl.program_id(1)
    base = x_ptr + (batch_idx * channels + chan_idx) * hw
    total = tl.zeros((), dtype=tl.float32)
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        vals = tl.load(base + idx, mask=mask, other=0.0)
        # hardsigmoid: clamp(x/6 + 0.5, 0, 1)
        h = tl.minimum(tl.maximum(vals / 6.0 + 0.5, 0.0), 1.0)
        total += tl.sum(h)
    mean = total / hw
    tl.store(out_ptr + batch_idx * channels + chan_idx, mean)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch_size, channels), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (batch_size, channels)
        _hardsigmoid_mean_kernel[grid](x, out, channels, hw, BLOCK=BLOCK)
        return out
