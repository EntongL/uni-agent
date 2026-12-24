import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add(x_ptr, param_ptr, out_ptr, total_elements, in_features,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < total_elements
    x = tl.load(x_ptr + offset, mask=mask)
    col_idx = offset % in_features
    param = tl.load(param_ptr + col_idx, mask=mask)
    leaky = tl.where(x > 0, x, 0.01 * x)
    result = leaky + param
    tl.store(out_ptr + offset, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.parameter = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        in_features = self.in_features
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _leaky_relu_add[(grid)](x, self.parameter, out, total_elements,
                                in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
