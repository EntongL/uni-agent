import torch
import triton
import triton.language as tl


@triton.jit
def _std_remainder_kernel(x_ptr, out_ptr, channels, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one (batch, channel) row.
    # x shape: (batch, in_channels, height, width); std over dim=1.
    # out shape: (batch, 1, height, width)
    # We compute std over the in_channels axis for each (batch, h, w) position.
    # Layout: x[b, c, h, w], contiguous. For a fixed (b, h, w), the c values
    # are strided by height*width.
    # Total output elements = batch * height * width.
    # We loop over output elements in tiles.
    hw = n_elements  # height * width
    # out element index -> (b, h, w)
    # For each output position (b, h, w), std over c in [0, in_channels)
    # x[b, c, h, w] = x_ptr[(b * in_channels + c) * hw + h * width + w]
    # We need in_channels and width as well. Pass them via strides.
    # Simpler: pass the full shape.
    # Actually let's just pass in_channels, height, width.
    pass


@triton.jit
def _std_remainder_kernel_v2(x_ptr, out_ptr, in_channels, height, width, batch, channels, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    hw = height * width
    # Each program handles BLOCK output positions.
    # Output position index i -> b = i // hw, rem = i % hw, h = rem // width, w = rem % width
    # For each such position, compute std over c in [0, in_channels)
    # x[b, c, h, w] is at x_ptr[(b * in_channels + c) * hw + h * width + w]
    for offset in range(0, BLOCK):
        idx = pid * BLOCK + offset
        if idx < batch * hw:
            b = idx // hw
            rem = idx % hw
            h = rem // width
            w = rem % width
            base = (b * in_channels) * hw + h * width + w
            # Load in_channels values
            c = tl.arange(0, 16)
            mask = c < in_channels
            vals = tl.load(x_ptr + (base + c * hw), mask=mask, other=0.0)
            mean = tl.sum(vals, axis=0) / in_channels
            diff = vals - mean
            var = tl.sum(diff * diff, axis=0) / (in_channels - 1)
            std = tl.sqrt(var)
            remainder = tl.fmod(std, channels)
            tl.store(out_ptr + idx, remainder)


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
        _std_remainder_kernel_v2[grid](
            x, out, in_channels, height, width, batch, self.channels,
            BLOCK=BLOCK,
        )
        return out
