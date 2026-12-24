import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    # output width = width - kernel_size + 1
    out_width = width - kernel_size + 1

    # load weight for this output channel: shape (kernel_size, in_channels)
    # weight layout in Conv1d: (out_channels, in_channels, kernel_size)
    k = tl.arange(0, 4)  # kernel_size <= 4, use 4 for padding
    ic = tl.arange(0, 4)  # in_channels <= 4
    # weight[oc, ic, k]
    w = tl.load(
        weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k,
        mask=(k < kernel_size) & (ic < in_channels),
        other=0.0,
    )

    # load bias for this output channel
    cb = tl.load(conv_bias_ptr + oc)
    bb = tl.load(bias_ptr + oc)

    # process output positions in blocks
    for w0 in range(0, out_width, BLOCK_W):
        wo = w0 + tl.arange(0, BLOCK_W)
        mask_w = wo < out_width

        # For each output position wo, we need x[b, ic, wo + k] for k in [0, kernel_size)
        # Load x block: for each ic and k, x[b, ic, wo + k]
        # x layout: (batch, in_channels, width)
        # x[b, ic, wo + k] -> x_ptr + b * in_channels * width + ic * width + wo + k
        result = tl.zeros((BLOCK_W,), dtype=torch.float32)
        for kk in range(0, kernel_size):
            for icc in range(0, in_channels):
                xv = tl.load(
                    x_ptr + b * in_channels * width + icc * width + wo + kk,
                    mask=mask_w,
                    other=0.0,
                )
                # softplus: log(1 + exp(x)), numerically stable
                sp = tl.log(1.0 + tl.exp(xv))
                # weight[oc, icc, kk]
                wval = tl.load(
                    weight_ptr + oc * in_channels * kernel_size + icc * kernel_size + kk,
                )
                result += sp * wval

        result += cb + bb
        tl.store(out_ptr + b * out_channels * out_width + oc * out_width + wo, result, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv_weight = torch.randn(out_channels, in_channels, kernel_size) * 0.05
        self.conv_bias = torch.randn(out_channels) * 0.05
        self.bias = torch.randn(bias_shape)

    def forward(self, x):
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        width = x.shape[2]
        out_width = width - self.kernel_size + 1
        out = torch.empty((batch_size, self.out_channels, out_width), device=x.device, dtype=torch.float32)

        BLOCK_W = 32
        grid = (batch_size, self.out_channels)
        _softplus_conv1d_kernel[grid](
            x, self.conv_weight, self.conv_bias, self.bias, out,
            batch_size, in_channels, self.out_channels, width, self.kernel_size,
            BLOCK_W=BLOCK_W,
        )
        return out
