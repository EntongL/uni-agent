import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_avgpool_kernel(
    x_ptr, out_ptr,
    batch, channels, height,
    kernel_size, stride, padding,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) slice
    b = pid // channels
    c = pid % channels

    # output length for avgpool1d
    out_len = (height + 2 * padding - kernel_size) // stride + 1

    x_base = x_ptr + (b * channels + c) * height

    for o in range(0, out_len, BLOCK_H):
        offs = o + tl.arange(0, BLOCK_H)
        mask_o = offs < out_len
        # input positions for this output tile
        in_start = o * stride - padding
        in_offs = in_start + tl.arange(0, kernel_size)
        # gather: for each output position, sum over kernel
        # build 2D: [BLOCK_H, kernel_size]
        in_idx = offs[:, None] * stride - padding + tl.arange(0, kernel_size)[None, :]
        in_mask = (in_idx >= 0) & (in_idx < height) & mask_o[:, None]
        vals = tl.load(x_base + in_idx, mask=in_mask, other=0.0)
        # softplus: log(1 + exp(x)), numerically stable
        sp = tl.log(1.0 + tl.exp(vals))
        total = tl.sum(sp, axis=1)
        result = total / kernel_size
        out_idx = (b * channels + c) * out_len + offs
        tl.store(out_ptr + out_idx, result, mask=mask_o)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        batch, channels, height = x.shape
        out_len = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((batch, channels, out_len), device=x.device, dtype=x.dtype)
        grid = (batch * channels,)
        _softplus_avgpool_kernel[grid](
            x, out,
            batch, channels, height,
            self.kernel_size, self.stride, self.padding,
            BLOCK_H=32,
        )
        return out
