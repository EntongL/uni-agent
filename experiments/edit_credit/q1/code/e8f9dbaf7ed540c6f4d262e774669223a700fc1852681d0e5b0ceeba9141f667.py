import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_elementwise_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, W = x.shape
        N = x.numel()
        sp = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _softplus_elementwise_kernel[grid](x, sp, N, BLOCK_SIZE=BLOCK_SIZE)
        x = F.conv1d(sp, self.conv1d.weight, self.conv1d.bias, stride=1, padding=0)
        x = x + self.bias
        return x.flatten().contiguous()
