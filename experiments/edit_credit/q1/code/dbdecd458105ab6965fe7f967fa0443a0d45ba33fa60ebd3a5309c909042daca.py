import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cos_kernel(X, Y, scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < X.numel()
    x = tl.load(X + offs, mask=mask)
    x = tl.clamp(x, -1.0, 1.0)
    y = tl.cos(x * scale)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        y = torch.empty_like(x)
        x = x.contiguous()
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _clamp_cos_kernel[grid](x, y, self.scale_factor, BLOCK_SIZE=BLOCK_SIZE)
        return y
