import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cos_kernel(X, Out, scale, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x = tl.clamp(x, -1.0, 1.0)
    y = tl.cos(x * scale)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp_cos_kernel[grid](x, out, self.scale_factor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
