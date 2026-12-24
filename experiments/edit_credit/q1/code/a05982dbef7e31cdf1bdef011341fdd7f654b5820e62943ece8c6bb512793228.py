import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_clamp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C, L,
    out_len, out_channels,
    stride, padding, kernel_size,
    clamp_min, clamp_max,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)   # out channel
    b = tl.program_id(1)   # batch
    o = tl.program_id(2)   # output position

    kk = tl.arange(0, BLOCK)
    km = kk < kernel_size

    # input taps x[b, n, o*stride - padding + k]  (in_channels == out_channels here)
    x_off = b * (C * L) + n * L + (o * stride - padding + kk)
    xv = tl.load(x_ptr + x_off, mask=km, other=0.0)
    xv = tl.clamp(xv, clamp_min, clamp_max)

    # weight w[n, n, k]
    w_off = n * (C * kernel_size) + n * kernel_size + kk
    wv = tl.load(w_ptr + w_off, mask=km, other=0.0)

    dot = tl.sum(xv * wv)
    bias = tl.load(b_ptr + n)

    out_off = b * (out_channels * out_len) + n * out_len + o
    tl.store(out_ptr + out_off, dot + bias)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, clamp_min, clamp_max):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.bias = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        B, C, L = x.shape
        out_len = (L + 2 * self.padding - self.kernel_size) // self.stride + 1
        # materialize a real torch buffer (zeros is an op, not an uninitialized empty)
        out = torch.zeros((B, self.out_channels, out_len), device=x.device, dtype=x.dtype)

        BLOCK = triton.next_power_of_2(max(self.kernel_size, 1))
        grid = (self.out_channels, B, out_len)
        _conv1d_clamp_kernel[grid](
            x, self.weight, self.bias, out,
            B, C, L,
            out_len, self.out_channels,
            self.stride, self.padding, self.kernel_size,
            self.clamp_min, self.clamp_max,
            BLOCK=BLOCK,
        )
        return out
