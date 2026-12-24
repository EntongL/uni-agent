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
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_b = tl.program_id(2)

    # input pointer for this batch
    x_base = x_ptr + pid_b * (C * L)
    # output pointer for this batch
    out_base = out_ptr + pid_b * (out_channels * out_len) + pid_o * out_len

    c_off = tl.arange(0, 4)
    k_off = tl.arange(0, 4)

    x_mask = (c_off[:, None] < C) & (k_off[None, :] < kernel_size)
    w_mask = (c_off[:, None] < C) & (k_off[None, :] < kernel_size)

    x_tile = tl.load(x_base + c_off[:, None] * L + (pid_o * stride - padding + k_off[None, :]),
                     mask=x_mask, other=0.0)
    x_tile = tl.clamp(x_tile, clamp_min, clamp_max)

    w_tile = tl.load(w_ptr + pid_o * (C * kernel_size) + c_off[:, None] * kernel_size + k_off[None, :],
                     mask=w_mask, other=0.0)

    acc = tl.sum(x_tile * w_tile)
    b_val = tl.load(b_ptr + pid_o)
    out_val = acc + b_val

    tl.store(out_base + pid_n, out_val)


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

        grid = (self.out_channels, self.kernel_size, B)
        _conv1d_clamp_kernel[grid](
            x, self.weight, self.bias, out,
            B, C, L,
            out_len, self.out_channels,
            self.stride, self.padding, self.kernel_size,
            self.clamp_min, self.clamp_max,
        )
        return out
