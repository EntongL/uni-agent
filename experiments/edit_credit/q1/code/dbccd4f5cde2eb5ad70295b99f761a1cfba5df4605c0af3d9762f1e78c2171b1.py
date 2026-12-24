import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_hardswish_kernel(X, M, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    m = tl.load(M)
    y = x * m
    # Hardswish: x * relu6(x + 3) / 6
    y = y * tl.maximum(0.0, tl.minimum(6.0, y + 3.0)) / 6.0
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mul_hardswish_kernel[grid](x_flat, self.multiplier, out_flat, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
