import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_where_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh via exp
    ex = tl.exp(2.0 * x)
    tanh_x = (ex - 1.0) / (ex + 1.0)
    out = tl.where(tanh_x >= 0, tanh_x, tl.zeros_like(tanh_x))
    tl.store(y_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_where_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
