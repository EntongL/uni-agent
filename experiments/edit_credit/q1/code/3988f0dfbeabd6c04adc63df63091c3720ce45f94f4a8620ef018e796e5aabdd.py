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

    out_width = width - kernel_size + 1

    cb = tl.load(conv_bias_ptr + oc)
    bb = tl.load(bias_ptr + oc)

    for w0 in range(0, out_width, BLOCK_W):
        wo = w0 + tl.arange(0, BLOCK_W)
        mask_w = wo < out_width

        result = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for kk in range(0, kernel_size):
            for icc in range(0, in_channels):
                xv = tl.load(
                    x_ptr + b * in_channels * width + icc * width + wo + kk,
                    mask=mask_w,
                    other=0.0,
                )
                # nn.Softplus: beta=1, threshold=20
                # if x > threshold: return x
                # else: return log(1 + exp(x))
                sp = tl.where(xv > 20.0, xv, tl.log(1.0 + tl.exp(xv)))
                wval = tl.load(
                    weight_ptr + oc * in_channels * kernel_size + icc * kernel_size + kk,
                )
                result += sp * wval

        result += cb + bb
        tl.store(out_ptr + b * out_channels * out_width + oc * out_width + wo, result, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        width = x.shape[2]
        out_channels = self.conv1d.out_channels
        kernel_size = self.conv1d.kernel_size[0]
        out_width = width - kernel_size + 1
        out = torch.empty((batch_size, out_channels, out_width), device=x.device, dtype=torch.float32)

        BLOCK_W = 32
        grid = (batch_size, out_channels)
        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            batch_size, in_channels, out_channels, width, kernel_size,
            BLOCK_W=BLOCK_W,
        )
        return out
