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
    T: tl.constexpr,
    BW: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    # (b, o) selected by a flat program id
    o = pid % out_channels
    b = pid // out_channels

    N: tl.constexpr = BLOCK_I * BLOCK_K
    nn = tl.arange(0, N)          # flat (in_ch, kernel) pair index
    w = tl.arange(0, BW)          # width tile

    i = nn // BLOCK_K             # in-channel index
    k = nn % BLOCK_K              # kernel-tap index
    i_ok = i < in_channels
    k_ok = k < kernel_size

    b_val = tl.load(b_ptr + o)
    bias_val = tl.load(bias_ptr + o)

    for t in tl.range(0, T):
        ow = t * BW + w                                  # (BW,)
        ow_ok = ow < out_width

        # 2D outer-broadcast: width (rows) x (in_ch,kernel) (cols)
        in_w = ow[:, None] * stride + k[None, :] * dilation - padding  # (BW, N)
        in_w_ok = (in_w >= 0) & (in_w < width)                         # (BW, N)

        x_off = (b * in_channels + i[None, :]) * width + in_w          # (BW, N)
        x_mask = i_ok[None, :] & k_ok[None, :] & in_w_ok
        x_val = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)         # (BW, N)

        w_off = (o * in_channels + i) * kernel_size + k                # (N,)
        w_mask = i_ok & k_ok
        w_val = tl.load(w_ptr + w_off, mask=w_mask, other=0.0)         # (N,)

        # sum over the (in_ch,kernel) columns -> one scalar per width
        acc = tl.sum(x_val * w_val[None, :], axis=1)                   # (BW,)
        res = tl.maximum(acc + b_val, bias_val)                        # (BW,)

        out_off = (b * out_channels + o) * out_width + ow              # (BW,)
        tl.store(out_ptr + out_off, res, mask=ow_ok)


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

        BW = 32
        T = triton.cdiv(out_width, BW)
        BLOCK_I = 4
        BLOCK_K = 4
        grid = (batch_size * out_channels,)
        _conv1d_max_kernel[grid](
            x, w, b, bias, out,
            batch_size, in_channels, out_channels, width, out_width,
            kernel_size, stride, padding, dilation,
            T=T, BW=BW, BLOCK_I=BLOCK_I, BLOCK_K=BLOCK_K,
        )
        return out
