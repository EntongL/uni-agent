import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_scalar_kernel(X, M, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    m = tl.load(M)
    y = tl.minimum(x, m)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_list, min_values_shape):
        super().__init__()
        self.parameter_list = nn.ParameterList(parameter_list)
        self.min_values = nn.Parameter(torch.randn(min_values_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        m_flat = self.min_values.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_scalar_kernel[grid](x_flat, m_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
