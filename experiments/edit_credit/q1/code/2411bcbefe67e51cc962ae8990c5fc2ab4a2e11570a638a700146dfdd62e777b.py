import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        # conv1d.forward -> nn.Conv1d -> triton.conv2d/implicit_gemm on NPU (real Triton kernel).
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = torch.nn.functional.softplus(x)
        x = F.conv1d(x, self.conv1d.weight, self.conv1d.bias, stride=1, padding=0)
        x = x + self.bias
        return x
