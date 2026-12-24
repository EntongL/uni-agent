import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_minimum_kernel(
    x1_ptr, x2_ptr, out_ptr,
    batch_size, in_channels, height, width,
    kernel_size, dilation, padding,
    BLOCK: tl.constexpr,
):
    # Output shape: (batch, in_channels * kernel_size * kernel_size, L)
    # where L = (height + 2*padding - dilation*(kernel_size-1) - 1) // 1 + 1
    # For each output element (b, c, kh, kw, l):
    #   l maps to (oh, ow) in the output spatial grid
    #   input position: (oh * 1 - padding + kh * dilation, ow * 1 - padding + kw * dilation)
    # F.unfold output layout: (batch, C*kh*kw, L) where the channel dim is c*kh*kw + kh*kw + kw
    # and L = oh * out_width + ow

    out_height = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // 1 + 1
    out_width = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // 1 + 1
    L = out_height * out_width
    channels = in_channels * kernel_size * kernel_size

    pid = tl.program_id(0)
    # Each program handles a chunk of the flattened (batch, channels, L) output
    total = batch_size * channels * L
    start = pid * BLOCK
    end = tl.minimum(start + BLOCK, total)

    for idx in range(start, end, BLOCK):
        # Decompose idx into (b, c, l)
        l = idx % L
        bc = idx // L
        c = bc % channels
        b = bc // channels

        # Decompose c into (ch, kh, kw)
        kw = c % kernel_size
        kh = (c // kernel_size) % kernel_size
        ch = c // (kernel_size * kernel_size)

        # Decompose l into (oh, ow)
        ow = l % out_width
        oh = l // out_width

        # Input spatial position
        ih = oh - padding + kh * dilation
        iw = ow - padding + kw * dilation

        # Bounds check
        valid = (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width)

        # Input layout: (batch, in_channels, height, width)
        in_offset = ((b * in_channels + ch) * height + ih) * width + iw
        x1_val = tl.load(x1_ptr + in_offset, mask=valid, other=0.0)
        x2_val = tl.load(x2_ptr + in_offset, mask=valid, other=0.0)
        result = tl.minimum(x1_val, x2_val)

        # Output layout: (batch, channels, L)
        out_offset = (b * channels + c) * L + l
        tl.store(out_ptr + out_offset, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, dilation, padding):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.in_channels = in_channels

    def forward(self, x1, x2):
        batch_size = x1.shape[0]
        in_channels = x1.shape[1]
        height = x1.shape[2]
        width = x1.shape[3]
        kernel_size = self.kernel_size
        dilation = self.dilation
        padding = self.padding

        out_height = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // 1 + 1
        out_width = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // 1 + 1
        L = out_height * out_width
        channels = in_channels * kernel_size * kernel_size
        total = batch_size * channels * L

        out = torch.empty((batch_size, channels, L), dtype=x1.dtype, device=x1.device)

        BLOCK = 256
        grid = (256,)
        _unfold_minimum_kernel[grid](
            x1, x2, out,
            batch_size, in_channels, height, width,
            kernel_size, dilation, padding,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
