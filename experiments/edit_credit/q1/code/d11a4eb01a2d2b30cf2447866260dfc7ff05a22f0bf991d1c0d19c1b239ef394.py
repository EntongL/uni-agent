import torch
import triton
import triton.language as tl


@triton.jit
def _std_remainder_kernel(x_ptr, out_ptr, in_channels, height, width, batch, channels, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    hw = height * width
    total = batch * hw
    # Vectorized: each program handles BLOCK output positions
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    b = idx // hw
    rem = idx % hw
    h = rem // width
    w = rem % width
    # base offset for x[b, 0, h, w]
    base = (b * in_channels) * hw + h * width + w
    # Load in_channels values: x[b, c, h, w] for c in [0, in_channels)
    # stride between consecutive c is hw
    c = tl.arange(0, 16)
    c_mask = c < in_channels
    # vals shape: (BLOCK, 16)
    offsets = base[:, None] + c[None, :] * hw
    full_mask = mask[:, None] & c_mask[None, :]
    vals = tl.load(x_ptr + offsets, mask=full_mask, other=0.0)
    # Compute mean over channel axis
    mean = tl.sum(vals, axis=1) / in_channels
    diff = vals - mean[:, None]
    var = tl.sum(diff * diff, axis=1) / (in_channels - 1)
    std = tl.sqrt(var)
    # remainder = std % channels  (channels is a positive int)
    # Use: std - channels * floor(std / channels)
    q = (std / channels).to(tl.int32)
    remainder = std - q.to(tl.float32) * channels
    tl.store(out_ptr + idx, remainder, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, channels):
        super(ModelNew, self).__init__()
        self.channels = channels

    def forward(self, x):
        batch, in_channels, height, width = x.shape
        out = torch.empty((batch, 1, height, width), device=x.device, dtype=x.dtype)
        total = batch * height * width
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _std_remainder_kernel[grid](
            x, out, in_channels, height, width, batch, self.channels,
            BLOCK=BLOCK,
        )
        return out
