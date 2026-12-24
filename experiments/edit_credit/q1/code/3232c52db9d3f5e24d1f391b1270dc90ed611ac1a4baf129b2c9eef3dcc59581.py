import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_bias_kernel(x_ptr, bias_ptr, out_ptr, n_elements, in_features, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    col = offs % in_features
    b = tl.load(bias_ptr + col, mask=mask)
    y = x + b
    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    result = tl.where(y > 0, scale * y, scale * alpha * (tl.exp(y) - 1))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.add_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        in_features = self.add_bias.shape[0]
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _selu_bias_kernel[grid](x, self.add_bias, out, n_elements, in_features, BLOCK=BLOCK)
        return out
