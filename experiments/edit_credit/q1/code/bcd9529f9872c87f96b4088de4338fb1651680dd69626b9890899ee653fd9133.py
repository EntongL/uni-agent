import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def cos_bias_kernel(X, Bias, Out, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    idx = offset + tl.arange(0, BLOCK_SIZE)
    mask = idx < total_elements
    x = tl.load(X + idx, mask=mask, other=0.0)
    result = tl.cos(x)
    bias_idx = idx % (32 * 32)
    b = tl.load(Bias + bias_idx, mask=mask, other=0.0)
    result = result + b
    tl.store(Out + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        cos_bias_kernel[grid](x, self.bias[0], out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
