import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_bias_kernel(x_ptr, bias_ptr, out_ptr,
                      batch_size, in_features,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    block_start = tl.program_id(1) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < in_features
    x = tl.load(x_ptr + row * in_features + offsets, mask=mask)
    x = tl.maximum(x, 0)
    bias = tl.load(bias_ptr + offsets, mask=mask)
    out = x + bias
    tl.store(out_ptr + row * in_features + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size = x.shape[0]
        in_features = self.in_features
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (batch_size, triton.cdiv(in_features, BLOCK_SIZE))
        _relu_bias_kernel[grid](x, self.bias, out,
                                batch_size, in_features,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
