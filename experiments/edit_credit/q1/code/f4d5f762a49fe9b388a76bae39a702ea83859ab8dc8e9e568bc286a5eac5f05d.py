import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(x_ptr, p_ptr, out_ptr, in_features, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # parameter is 1-D of length in_features, broadcast across batch rows
    p_off = offs % in_features
    p = tl.load(p_ptr + p_off, mask=mask)
    y = tl.where(x > 0, x, 0.01 * x)
    y = y + p
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.parameter = nn.Parameter(torch.randn(in_features))
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_add_kernel[grid](
            x, self.parameter, out, self.in_features, n_elements, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
