import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(x_ptr, out_ptr, padding_value, batch_size, in_channels, height, width):
    # output shape: (batch, in_channels, height+2, width+2)
    # inner exp region at output offset [c, h+1, w+1]
    # grid: (batch * in_channels * height_blocks, )
    pid = tl.program_id(0)
    # Each program handles one (batch, channel) plane of size height x width
    # We'll tile over the plane
    plane = pid  # batch * in_channels + c
    # Compute output base pointer for this plane
    # out layout: [batch, in_channels, H+2, W+2]
    H_out = height + 2
    W_out = width + 2
    plane_size_out = H_out * W_out
    out_base = out_ptr + plane * plane_size_out

    # Fill the entire output plane with padding_value first
    # Then write exp(x) into the inner region
    # Tile over the output plane
    TILE = 64
    for h0 in range(0, H_out, TILE):
        for w0 in range(0, W_out, TILE):
            h_idx = h0 + tl.arange(0, TILE)
            w_idx = w0 + tl.arange(0, TILE)
            h_mask = h_idx < H_out
            w_mask = w_idx < W_out
            mask = h_mask[:, None] & w_mask[None, :]
            # Check if this is in the inner region (h+1, w+1)
            inner_h = (h_idx >= 1) & (h_idx < height + 1)
            inner_w = (w_idx >= 1) & (w_idx < width + 1)
            inner_mask = inner_h[:, None] & inner_w[None, :]
            # For inner region, load from x and compute exp
            # x layout: [batch, in_channels, height, width]
            x_base = x_ptr + plane * (height * width)
            # inner coordinates
            ih = h_idx - 1  # 0..height-1
            iw = w_idx - 1  # 0..width-1
            x_mask = inner_mask & (ih < height)[:, None] & (iw < width)[None, :]
            x_val = tl.load(x_base + ih[:, None] * width + iw[None, :], mask=x_mask, other=0.0)
            exp_val = tl.exp(x_val)
            # For padding region, use padding_value
            val = tl.where(inner_mask, exp_val, padding_value)
            tl.store(out_base + h_idx[:, None] * W_out + w_idx[None, :], val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x):
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch_size, in_channels, height + 2, width + 2), device=x.device, dtype=x.dtype)
        grid = (batch_size * in_channels,)
        _exp_pad_kernel[grid](x, out, self.padding_value, batch_size, in_channels, height, width)
        return out
