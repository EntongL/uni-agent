import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    k = tl.arange(0, 4)
    ic = tl.arange(0, 4)
    k_mask = k < kernel_size
    ic_mask = ic < in_channels
    w = tl.load(
        weight_ptr + oc * in_channels * kernel_size + ic[:, None] * kernel_size + k[None, :],
        mask=ic_mask[:, None] & k_mask[None, :],
        other=0.0,
    )  # (4, 4)

    out_width = width - kernel_size + 1

    for w0 in range(0, out_width, BLOCK_W):
        wo = w0 + tl.arange(0, BLOCK_W)
        wo_mask = wo < out_width

        x_tile = tl.load(
            x_ptr + b * in_channels * width
            + ic[:, None, None] * width
            + (wo[None, :, None] + k[None, None, :]),
            mask=ic_mask[:, None, None] & wo_mask[None, :, None] & k_mask[None, None, :],
            other=0.0,
        )  # (4, BLOCK_W, 4)

        x_sp = tl.log(1.0 + tl.exp(x_tile))  # (4, BLOCK_W, 4)

        # sum over both ic (axis 0) and k (axis 2)
        result = tl.sum(tl.sum(w[:, None, :] * x_sp, axis=2), axis=0)  # (BLOCK_W,)

        cb = tl.load(conv_bias_ptr + oc)
        mb = tl.load(bias_ptr + oc)

        tl.store(
            out_ptr + (b * out_channels + oc) * out_width + wo,
            result + cb + mb,
            mask=wo_mask,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv_bias = nn.Parameter(torch.randn(out_channels))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out_width = x.shape[2] - self.kernel_size + 1
        out = torch.empty(
            (x.shape[0], self.out_channels, out_width),
            device=x.device, dtype=x.dtype,
        )
        grid = (x.shape[0], self.out_channels)
        _softplus_conv1d_kernel[grid](
            x, self.conv_weight, self.conv_bias, self.bias, out,
            self.in_channels, self.out_channels, x.shape[2], self.kernel_size,
            BLOCK_W=64,
        )
        return out
