import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sign_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total
    x = tl.load(X + offsets, mask=mask)
    xr = tl.maximum(x, 0.0)
    s = tl.where(xr > 0, 1.0, 0.0)
    tl.store(OUT + offsets, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_sign_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
