import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cos_kernel(x_ptr, out_ptr, N, scale_factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.clamp(x, -1.0, 1.0)
    y = tl.cos(x * scale_factor)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clamp_cos_kernel[grid](x, out, N, self.scale_factor, BLOCK_SIZE=BLOCK_SIZE)
        return out
