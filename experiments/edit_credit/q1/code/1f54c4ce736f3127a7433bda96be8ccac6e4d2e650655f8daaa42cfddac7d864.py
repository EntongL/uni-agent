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
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    n = tl.program_id(0)   # out channel
    b = tl.program_id(1)   # batch
    o = tl.program_id(2)   # output position

    c = tl.arange(0, BLOCK_C)
    k = tl.arange(0, BLOCK_K)
    cm = c < C
    km = k < kernel_size
    m2 = cm[:, None] & km[None, :]

    # input taps x[b, c, o*stride - padding + k]
    x_off = b * (C * L) + c[:, None] * L + (o * stride - padding + k[None, :])
    xv = tl.load(x_ptr + x_off, mask=m2, other=0.0)
    xv = tl.clamp(xv, clamp_min, clamp_max)

    # weight w[n, c, k]
    w_off = n * (C * kernel_size) + c[:, None] * kernel_size + k[None, :]
    wv = tl.load(w_ptr + w_off, mask=m2, other=0.0)

    # accumulate in float64 to avoid NPU fp32 reduction-order rounding drift
    dot = tl.sum(xv.to(tl.float64) * wv.to(tl.float64))
    bias = tl.load(b_ptr + n).to(tl.float64)

    out_off = b * (out_channels * out_len) + n * out_len + o
    tl.store(out_ptr + out_off, (dot + bias).to(out_ptr.dtype.element_ty))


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
        out = torch.empty((B, self.out_channels, out_len), device=x.device, dtype=x.dtype)

        BLOCK_C = triton.next_power_of_2(max(C, 1))
        BLOCK_K = triton.next_power_of_2(max(self.kernel_size, 1))
        grid = (self.out_channels, B, out_len)
        _conv1d_clamp_kernel[grid](
            x, self.weight, self.bias, out,
            B, C, L,
            out_len, self.out_channels,
            self.stride, self.padding, self.kernel_size,
            self.clamp_min, self.clamp_max,
            BLOCK_C=BLOCK_C,
            BLOCK_K=BLOCK_K,
        )
        return out
