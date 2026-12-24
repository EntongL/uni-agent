import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_and_conv1d_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    length,
    IN_CHANNELS: tl.constexpr,
    OUT_CHANNELS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    STRIDE: tl.constexpr,
    DILATION: tl.constexpr,
    PAD_WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Each program handles one (batch, out_channel) pair
    pid = tl.program_id(0)
    b = pid // OUT_CHANNELS
    oc = pid % OUT_CHANNELS

    padded_len = length + 2 * PAD_WIDTH
    out_len = (padded_len - DILATION * (KERNEL_SIZE - 1) - 1) // STRIDE + 1

    for t0 in range(0, out_len, BLOCK_T):
        t_idx = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_idx < out_len
        acc = tl.zeros([BLOCK_T], dtype=x_ptr.dtype.element_ty)
        for k in tl.range(KERNEL_SIZE):
            # position in padded array
            padded_pos = t_idx * STRIDE + k * DILATION
            # position in original array
            orig_pos = padded_pos - PAD_WIDTH
            in_mask = t_mask & (orig_pos >= 0) & (orig_pos < length)
            for ic in tl.range(IN_CHANNELS):
                xv = tl.load(x_ptr + (b * IN_CHANNELS + ic) * length + orig_pos,
                             mask=in_mask, other=0.0)
                wv = tl.load(w_ptr + (oc * IN_CHANNELS + ic) * KERNEL_SIZE + k)
                acc += xv * wv
        bias_val = tl.load(bias_ptr + oc)
        result = acc + bias_val
        tl.store(out_ptr + (b * OUT_CHANNELS + oc) * out_len + t_idx, result, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, pad_width):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.pad_width = pad_width
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.bias = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        batch_size, in_channels, length = x.shape
        padded_len = length + 2 * self.pad_width
        out_len = (padded_len - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((batch_size, self.out_channels, out_len), device=x.device, dtype=x.dtype)
        grid = (batch_size * self.out_channels,)
        _pad_and_conv1d_kernel[grid](
            x, self.weight, self.bias, out,
            length,
            IN_CHANNELS=in_channels,
            OUT_CHANNELS=self.out_channels,
            KERNEL_SIZE=self.kernel_size,
            STRIDE=self.stride,
            DILATION=self.dilation,
            PAD_WIDTH=self.pad_width,
            BLOCK_T=128,
        )
        return out
