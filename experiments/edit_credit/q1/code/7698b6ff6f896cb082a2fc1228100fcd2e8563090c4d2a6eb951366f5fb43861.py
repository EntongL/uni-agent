import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_hardswish_kernel(x, out,
                                batch_size, in_channels, width_out,
                                BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # batch * in_channels + channel
    block_start = tl.program_id(1) * BLOCK_SIZE
    # output positions in this block
    offs_out = block_start + tl.arange(0, BLOCK_SIZE)
    mask_out = offs_out < width_out

    # decode batch and channel
    b = row // in_channels
    c = row % in_channels

    # input base pointer: x[b, c, :]
    x_base = x + (b * in_channels + c) * (width_out * 2)
    # input positions: 2 * out_pos and 2 * out_pos + 1
    x0 = tl.load(x_base + 2 * offs_out, mask=mask_out)
    x1 = tl.load(x_base + 2 * offs_out + 1, mask=mask_out)
    avg = (x0 + x1) * 0.5

    # Hardswish: x * relu6(x + 3) / 6
    avg_sw = avg + 3
    avg_sw = tl.maximum(tl.minimum(avg_sw, 6), 0)
    y = avg * avg_sw / 6

    out_base = out + (b * in_channels + c) * width_out
    tl.store(out_base + offs_out, y, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        width_out = width // 2
        out = torch.empty((batch_size, in_channels, width_out), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 16
        grid = (batch_size * in_channels, triton.cdiv(width_out, BLOCK_SIZE))
        _avgpool1d_hardswish_kernel[grid](x, out, batch_size, in_channels, width_out,
                                          BLOCK_SIZE=BLOCK_SIZE)
        return out
