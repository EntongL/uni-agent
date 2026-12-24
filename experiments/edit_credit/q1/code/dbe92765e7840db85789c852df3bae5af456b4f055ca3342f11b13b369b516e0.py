import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_channel_kernel(x_ptr, out_ptr, channels, n_rows, BLOCK: tl.constexpr):
    # Each program handles one output element (batch, h, w) across all channels.
    row = tl.program_id(0)
    # input layout: [batch, channels, ...spatial]. For a fixed (batch, spatial)
    # the channels are strided by spatial_size = n_rows * channels // ... we pass
    # the channel stride via channels*spatial. Simpler: treat as 2D [n_rows, channels]
    # is wrong for layout. Instead we reduce over the contiguous channel axis by
    # relying on input being reshaped to [n_rows, channels] in host code.
    base = x_ptr + row * channels
    acc = tl.full((BLOCK,), float('-inf'), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    mask = offs < channels
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    acc = tl.maximum(acc, tl.log2(vals.to(tl.float32)))
    tl.store(out_ptr + row, tl.max(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch = shape[0]
        channels = shape[1]
        spatial = 1
        for d in shape[2:]:
            spatial *= d
        # Permute so channels become contiguous: [batch, spatial, channels]
        # input is [batch, channels, spatial...]; move dim1 to last.
        x2 = x.permute(0, *range(2, len(shape)), 1).contiguous()  # [batch, spatial..., channels]
        x2 = x2.view(-1, channels)
        n_rows = x2.shape[0]
        out = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(channels)
        _log2_max_channel_kernel[(n_rows,)](x2, out, channels, n_rows, BLOCK=BLOCK)
        out_shape = [batch] + list(shape[2:])
        return out.view(out_shape)
