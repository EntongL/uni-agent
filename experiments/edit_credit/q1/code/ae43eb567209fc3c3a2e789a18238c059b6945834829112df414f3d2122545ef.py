import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leakyrelu_add_kernel(x_ptr, param_ptr, out_ptr, in_features, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # total elements = 64 * 128 = 8192, so we need 64 programs with BLOCK_SIZE=128
    vals = tl.load(x_ptr + offs)
    param_idx = offs % in_features
    param = tl.load(param_ptr + param_idx)
    result = tl.where(vals > 0, vals, 0.01 * vals) + param
    tl.store(out_ptr + offs, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.parameter = nn.Parameter(torch.randn(in_features))
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 128
        grid_size = total_elements // BLOCK_SIZE
        _leakyrelu_add_kernel[(grid_size,)](x, self.parameter, out, self.in_features, BLOCK_SIZE)
        return out
