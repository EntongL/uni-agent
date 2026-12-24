import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_avgpool_kernel(
    x_ptr, out_ptr,
    batch, channels, height,
    stride, padding,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    out_len = (height + 2 * padding - KERNEL_SIZE) // stride + 1

    x_base = x_ptr + (b * channels + c) * height

    for o in range(0, out_len, BLOCK_H):
        offs = o + tl.arange(0, BLOCK_H)
        mask_o = offs < out_len
        in_idx = offs[:, None] * stride - padding + tl.arange(0, KERNEL_SIZE)[None, :]
        in_mask = (in_idx >= 0) & (in_idx < height) & mask_o[:, None]
        vals = tl.load(x_base + in_idx, mask=in_mask, other=0.0)
        sp = tl.log(1.0 + tl.exp(vals))
        # count_include_pad=False: only count valid (non-padding) elements
        count = tl.sum(in_mask.to(sp.dtype), axis=1)
        total = tl.sum(sp, axis=1)
        result = total / count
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
            self.stride, self.padding,
            KERNEL_SIZE=self.kernel_size,
            BLOCK_H=32,
        )
        return out
