import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_kernel(
    x_ptr, out_ptr,
    width, out_width,
    in_channels,
    kernel_size, stride,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) row
    batch = pid // in_channels
    channel = pid % in_channels

    row_ptr = x_ptr + (batch * in_channels + channel) * width

    for ow in range(0, out_width, BLOCK_W):
        ow_off = ow + tl.arange(0, BLOCK_W)
        ow_mask = ow_off < out_width
        start = ow_off * stride
        # gather kernel_size taps
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for k in range(0, kernel_size):
            idx = start + k
            mask = ow_mask & (idx < width)
            val = tl.load(row_ptr + idx, mask=mask, other=0.0)
            acc += tl.abs(val)
        result = acc / kernel_size
        out_row = out_ptr + (batch * in_channels + channel) * out_width
        tl.store(out_row + ow_off, result, mask=ow_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, stride):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        x = x.contiguous()
        batch, channels, width = x.shape
        out_width = (width - self.kernel_size) // self.stride + 1
        out = torch.empty((batch, channels, out_width), dtype=x.dtype, device=x.device)
        grid = (batch * channels,)
        _avgpool1d_kernel[grid](
            x, out,
            width, out_width,
            channels,
            self.kernel_size, self.stride,
            BLOCK_W=32,
        )
        return out
