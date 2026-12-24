import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(x_ptr, bias_ptr, out_ptr, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for tile_idx in range(pid, total_elements // BLOCK_SIZE, num_progs):
        offset = tile_idx * BLOCK_SIZE
        indices = offset + tl.arange(0, BLOCK_SIZE)
        x_val = tl.load(x_ptr + indices)
        bias_idx = indices % 1024
        bias_val = tl.load(bias_ptr + bias_idx)
        result = tl.cos(x_val) + bias_val
        tl.store(out_ptr + indices, result)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 32
        grid = (256,)
        _cos_bias_kernel[grid](x, self.bias[0], out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
