import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _expm1_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask)
    # expm1(v): Taylor series for small |v| to avoid catastrophic
    # cancellation in exp(v)-1; exp(v)-1 otherwise. All float32.
    small = tl.abs(v) < 0.5
    series = v * (1.0 + v * (0.5 + v * (1.0 / 6.0 + v * (1.0 / 24.0
                + v * (1.0 / 120.0 + v * (1.0 / 720.0 + v * (1.0 / 5040.0)))))))
    big = tl.exp(v) - 1.0
    result = tl.where(small, series, big)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        conv = F.conv1d(
            x,
            self.conv1d.weight,
            self.conv1d.bias,
            self.conv1d.stride,
            self.conv1d.padding,
            self.conv1d.dilation,
            self.conv1d.groups,
        )
        conv = (conv + self.bias).contiguous()
        out = torch.empty_like(conv)
        n = conv.numel()
        BLOCK = 1024
        grid = ((n + BLOCK - 1) // BLOCK,)
        _expm1_kernel[grid](conv, out, n, BLOCK=BLOCK)
        return out
