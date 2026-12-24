import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(x_ptr, param_ptr, out_ptr, n_elements, param_len, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    p = tl.load(param_ptr + (offs % param_len), mask=mask)
    y = tl.where(x > 0, x, 0.01 * x)
    y = y + p
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.parameter = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        x = x.contiguous()
        param = self.parameter.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_add_kernel[grid](x, param, out, n_elements, self.in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
