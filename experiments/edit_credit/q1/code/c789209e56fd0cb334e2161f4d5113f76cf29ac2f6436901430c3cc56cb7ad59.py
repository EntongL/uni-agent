import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_padded_ptr, w_ptr, bias_ptr, out_ptr,
    padded_len,
    IN_CHANNELS: tl.constexpr,
    OUT_CHANNELS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    STRIDE: tl.constexpr,
    DILATION: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // OUT_CHANNELS
    oc = pid % OUT_CHANNELS

    out_len = (padded_len - DILATION * (KERNEL_SIZE - 1) - 1) // STRIDE + 1

    for t0 in range(0, out_len, BLOCK_T):
        t_idx = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_idx < out_len
        acc = tl.zeros([BLOCK_T], dtype=x_padded_ptr.dtype.element_ty)
        for k in tl.range(KERNEL_SIZE):
            in_pos = t_idx * STRIDE + k * DILATION
            in_mask = t_mask & (in_pos < padded_len)
            for ic in tl.range(IN_CHANNELS):
                xv = tl.load(x_padded_ptr + (b * IN_CHANNELS + ic) * padded_len + in_pos,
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
        x_padded = F.pad(x, (self.pad_width, self.pad_width))
        batch_size, in_channels, padded_len = x_padded.shape
        out_len = (padded_len - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((batch_size, self.out_channels, out_len), device=x.device, dtype=x.dtype)
        grid = (batch_size * self.out_channels,)
        _conv1d_kernel[grid](
            x_padded, self.weight, self.bias, out,
            padded_len,
            IN_CHANNELS=in_channels,
            OUT_CHANNELS=self.out_channels,
            KERNEL_SIZE=self.kernel_size,
            STRIDE=self.stride,
            DILATION=self.dilation,
            BLOCK_T=128,
        )
        return out
