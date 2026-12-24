import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    bias_ptr,
    out_ptr,
    batch_size,
    in_channels,
    out_channels,
    width,
    out_width,
    kernel_size,
    stride,
    padding,
    dilation,
    BLOCK_O: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_w = tl.program_id(2)

    o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
    i = tl.arange(0, BLOCK_I)
    k = tl.arange(0, BLOCK_K)

    ow = pid_w
    ow_valid = ow < out_width
    obase = (pid_b * out_channels + o) * out_width + ow

    in_w = ow * stride + k * dilation - padding
    # + 0*o materialises an O dimension so x_off is (O,I,K) like w_off.
    x_off = (((pid_b * in_channels + i) * width + in_w) + 0 * o).to(tl.int64)
    xmask = (o < out_channels) & (i < in_channels) & (k < kernel_size) & ow_valid
    x_val = tl.load(x_ptr + x_off, mask=xmask, other=0.0)

    w_off = (o * in_channels + i) * kernel_size + k
    wmask = (o < out_channels) & (i < in_channels) & (k < kernel_size)
    w_val = tl.load(w_ptr + w_off, mask=wmask, other=0.0)

    acc = tl.sum(x_val * w_val, axis=2)

    b_val = tl.load(b_ptr + o, mask=(o < out_channels), other=0.0)
    acc = acc + b_val[:, None]

    bias_val = tl.load(bias_ptr + o, mask=(o < out_channels), other=0.0)
    res = tl.maximum(acc, bias_val[:, None])

    out_mask = (o < out_channels) & ow_valid
    tl.store(out_ptr + obase, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        dilation = self.conv.dilation[0]
        out_width = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        x = x.contiguous()
        w = self.conv.weight
        b = self.conv.bias
        bias = self.bias

        out = torch.empty((batch_size, out_channels, out_width), device=x.device, dtype=x.dtype)

        BLOCK_O = 16
        BLOCK_I = 4
        BLOCK_K = 4
        grid = (batch_size, triton.cdiv(out_channels, BLOCK_O), out_width)
        _conv1d_max_kernel[grid](
            x, w, b, bias, out,
            batch_size, in_channels, out_channels, width, out_width,
            kernel_size, stride, padding, dilation,
            BLOCK_O=BLOCK_O, BLOCK_I=BLOCK_I, BLOCK_K=BLOCK_K,
        )
        return out
