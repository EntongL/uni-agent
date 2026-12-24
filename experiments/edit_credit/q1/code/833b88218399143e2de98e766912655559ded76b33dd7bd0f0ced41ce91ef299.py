import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_clamp_min_kernel(X, Y, clamp_min_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.tanh(x)
    y = tl.maximum(y, clamp_min_value)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, clamp_min_value):
        super().__init__()
        self.input_size = input_size
        self.clamp_min_value = clamp_min_value

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_clamp_min_kernel[grid](x, y, self.clamp_min_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
