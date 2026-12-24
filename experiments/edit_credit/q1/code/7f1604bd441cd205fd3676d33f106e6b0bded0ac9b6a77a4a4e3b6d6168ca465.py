import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.erf(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # weight: reproduce nn.Conv1d default Kaiming-uniform init
        k = kernel_size
        fan_in = in_channels * k
        bound = 1.0 / math.sqrt(fan_in)
        self.weight = nn.Parameter(torch.empty((out_channels, in_channels, k), dtype=torch.float32).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(bias_shape, dtype=torch.float32).normal_())

    def forward(self, x):
        x = x.contiguous()
        b, in_c, width = x.shape
        out_c = self.out_channels
        k = self.kernel_size
        stride = self.stride
        pad = self.padding
        out_w = (width + 2 * pad - k) // stride + 1

        # erf applied elementwise in a real Triton kernel (the novel operator).
        x_erf = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        _erf_kernel[(triton.cdiv(N, BLOCK_SIZE),)](x, x_erf, N, BLOCK_SIZE=BLOCK_SIZE)

        weight = self.weight.contiguous()
        bias = self.bias.contiguous()

        # conv1d + broadcast bias
        y = F.conv1d(x_erf, weight, None, stride=stride, padding=pad)
        y = y + bias
        return y
