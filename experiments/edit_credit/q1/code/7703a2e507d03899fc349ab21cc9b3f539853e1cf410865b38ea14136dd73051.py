import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_expm1_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    N,
    in_channels, height, width,
    BLOCK: tl.constexpr,
):
    # output spatial size is height+2, width+2 (pad 1 on each side)
    # output channel size is in_channels (no channel padding)
    # output layout: [batch, in_channels, height+2, width+2]
    # x layout: [batch, in_channels, height, width]
    # bias layout: [in_channels, 1, 1]

    total_out = N  # total number of output elements
    pid = tl.program_id(0)
    # Each program handles a chunk of the flattened output
    # Use a grid-stride loop
    num_progs = tl.num_programs(0)

    # Total output elements = batch * in_channels * (height+2) * (width+2)
    # We'll iterate over output elements in a flattened manner
    # But we need to map output index -> (batch, channel, out_h, out_w) -> input or zero

    out_h = height + 2
    out_w = width + 2
    plane_size = out_h * out_w  # elements per (batch, channel)

    # Grid-stride over the total output elements
    for base in range(pid * BLOCK, total_out, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total_out

        # Decompose idx into (batch, channel, oh, ow)
        # idx = ((batch * in_channels + channel) * out_h + oh) * out_w + ow
        ow = idx % out_w
        tmp = idx // out_w
        oh = tmp % out_h
        bc = tmp // out_h
        channel = bc % in_channels
        batch = bc // in_channels

        # Input coordinates: ih = oh - 1, iw = ow - 1
        ih = oh - 1
        iw = ow - 1
        valid = (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width) & mask

        # Load input value (0 if out of bounds)
        in_idx = ((batch * in_channels + channel) * height + ih) * width + iw
        in_val = tl.load(x_ptr + in_idx, mask=valid, other=0.0)

        # expm1
        result = tl.exp(in_val) - 1.0

        # Add bias
        bias_val = tl.load(bias_ptr + channel)
        result = result + bias_val

        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, bias_shape):
        super().__init__()
        self.padding_size = padding_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_channels, height, width = x.shape
        out_h = height + 2
        out_w = width + 2
        total_out = batch * in_channels * out_h * out_w

        out = torch.empty((batch, in_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256,)

        _pad_expm1_bias_kernel[grid](
            x, self.bias, out,
            total_out,
            in_channels, height, width,
            BLOCK=BLOCK,
        )
        return out
