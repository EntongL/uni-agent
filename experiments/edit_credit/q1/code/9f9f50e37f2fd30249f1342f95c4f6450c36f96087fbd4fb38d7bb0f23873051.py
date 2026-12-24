import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mul_hardswish(X, Y, MULT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    m = tl.load(MULT)
    x = tl.load(X + offs, mask=mask)
    scaled = x * m
    # nn.Hardswish: x * clamp(x + 3, 0, 1) / 6
    out = scaled * tl.maximum(0.0, tl.minimum(1.0, scaled + 3.0)) / 6.0
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(float(multiplier_value)))

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fused_mul_hardswish[grid](x, y, self.multiplier, n, BLOCK_SIZE=BLOCK_SIZE)
        return [y]
