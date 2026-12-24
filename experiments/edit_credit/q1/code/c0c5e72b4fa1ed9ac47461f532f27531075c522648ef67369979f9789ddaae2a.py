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
    BLOCK_W: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_w = tl.program_id(2)

    # Per-dimension index vectors.
    o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
    wv = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    i = tl.arange(0, BLOCK_I)
    k = tl.arange(0, BLOCK_K)

    o_ok = o < out_channels
    w_ok = wv < out_width
    i_ok = i < in_channels
    k_ok = k < kernel_size

    # Every operand below is a real (O,W,I,K) tensor: each term carries its own
    # dim plus 0*the other three, so leading dims always match (O) and the
    # broadcast never collapses to a bare scalar-vs-vector op.
    x_off = ((pid_b * in_channels + i) * width
             + (wv * stride + k * dilation - padding)) + 0 * o
    x_mask = o_ok & w_ok & i_ok & k_ok

    w_off = ((o * in_channels + i) * kernel_size + k) + 0 * wv
    w_mask = o_ok & i_ok & k_ok

    x_val = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)
    w_val = tl.load(w_ptr + w_off, mask=w_mask, other=0.0)

    acc = tl.sum(x_val * w_val, axis=2)  # (O,W,I)
    acc = tl.sum(acc, axis=2)            # (O,W)

    b_val = tl.load(b_ptr + o, mask=o_ok, other=0.0)
    bias_val = tl.load(bias_ptr + o, mask=o_ok, other=0.0)
    res = tl.maximum(acc + b_val[:, None], bias_val[:, None])  # (O,W)

    out_off = (pid_b * out_channels + o) * out_width + wv
    out_mask = o_ok & w_ok
    tl.store(out_ptr + out_off, res, mask=out_mask)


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
        BLOCK_W = 8
        BLOCK_I = 4
        BLOCK_K = 4
        grid = (batch_size, triton.cdiv(out_channels, BLOCK_O), triton.cdiv(out_width, BLOCK_W))
        _conv1d_max_kernel[grid](
            x, w, b, bias, out,
            batch_size, in_channels, out_channels, width, out_width,
            kernel_size, stride, padding, dilation,
            BLOCK_O=BLOCK_O, BLOCK_W=BLOCK_W, BLOCK_I=BLOCK_I, BLOCK_K=BLOCK_K,
        )
        return out
