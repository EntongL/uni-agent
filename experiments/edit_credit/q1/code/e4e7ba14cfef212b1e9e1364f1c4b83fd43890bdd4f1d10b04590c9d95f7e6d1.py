import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_sigmoid_bias_kernel(x_ptr, bias_ptr, out_ptr, n_elements, in_features, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    # sigmoid: 1 / (1 + exp(-sp))
    sig = tl.sigmoid(sp)
    bias = tl.load(bias_ptr + (offs % in_features), mask=mask)
    tl.store(out_ptr + offs, sig + bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _softplus_sigmoid_bias_kernel[grid](x, self.bias, out, n_elements, self.in_features, BLOCK=BLOCK)
        return out
