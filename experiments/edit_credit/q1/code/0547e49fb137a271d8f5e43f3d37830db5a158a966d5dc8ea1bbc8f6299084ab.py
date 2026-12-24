import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(x_ptr, param_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    p = tl.load(param_ptr + (offsets % tl.num_programs(1)), mask=mask)
    y = tl.where(x > 0, x, 0.01 * x)
    y = y + p
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.parameter = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        in_features = self.in_features
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE), in_features)
        _leaky_relu_add_kernel[grid](x, self.parameter, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
