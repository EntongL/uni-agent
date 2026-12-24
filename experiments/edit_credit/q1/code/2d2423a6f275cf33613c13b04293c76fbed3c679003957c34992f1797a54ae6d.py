import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels, length,
    kernel_size, stride, padding,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out = (length + 2 * padding - kernel_size) // stride + 1
    oc = pid % out_channels
    b = pid // out_channels

    l_off = tl.arange(0, BLOCK_L)
    l_mask = l_off < n_out

    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for ic in range(in_channels):
        for k in range(kernel_size):
            in_pos = l_off * stride + k - padding
            in_mask = l_mask & (in_pos >= 0) & (in_pos < length)
            xv = tl.load(x_ptr + (b * in_channels + ic) * length + in_pos,
                         mask=in_mask, other=0.0)
            wv = tl.load(w_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
            acc += xv * wv

    bias = tl.load(b_ptr + oc)
    acc += bias

    out_ptr + (b * out_channels + oc) * n_out + l_off
    tl.store(out_ptr + (b * out_channels + oc) * n_out + l_off, acc, mask=l_mask)


@triton.jit
def _cat_kernel(
    conv_out_ptr, add_ptr, result_ptr,
    out_channels, num_features_to_cat, n_out,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    total_ch = out_channels + num_features_to_cat
    b = pid // total_ch
    ch = pid % total_ch

    l_off = tl.arange(0, BLOCK_L)
    l_mask = l_off < n_out

    if ch < out_channels:
        val = tl.load(conv_out_ptr + (b * out_channels + ch) * n_out + l_off,
                      mask=l_mask, other=0.0)
    else:
        val = tl.load(add_ptr + (b * num_features_to_cat + (ch - out_channels)) * n_out + l_off,
                      mask=l_mask, other=0.0)

    tl.store(result_ptr + (b * total_ch + ch) * n_out + l_off, val, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, num_features_to_cat):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.num_features_to_cat = num_features_to_cat
        self.weight = torch.randn(out_channels, in_channels, kernel_size) * 0.05
        self.bias = torch.zeros(out_channels)

    def forward(self, x, additional_features):
        batch_size, in_channels, length = x.shape
        n_out = (length + 2 * self.padding - self.kernel_size) // self.stride + 1
        total_ch = self.out_channels + self.num_features_to_cat

        conv_out = torch.empty((batch_size, self.out_channels, n_out),
                               device=x.device, dtype=x.dtype)
        result = torch.empty((batch_size, total_ch, n_out),
                             device=x.device, dtype=x.dtype)

        BLOCK_L = 128
        grid_conv = (batch_size * self.out_channels,)
        _conv1d_kernel[grid_conv](
            x, self.weight, self.bias, conv_out,
            batch_size, in_channels, self.out_channels, length,
            self.kernel_size, self.stride, self.padding,
            BLOCK_L=BLOCK_L,
        )

        grid_cat = (batch_size * total_ch,)
        _cat_kernel[grid_cat](
            conv_out, additional_features, result,
            self.out_channels, self.num_features_to_cat, n_out,
            BLOCK_L=BLOCK_L,
        )

        return result
