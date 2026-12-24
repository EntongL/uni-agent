import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_mul_kernel(X, Y, M, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    m = tl.load(M)
    y = x * m
    # hardswish: y * relu6(y + 3) / 6
    y = y * tl.maximum(tl.minimum(y + 3.0, 6.0), 0.0) / 6.0
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(float(multiplier_value)))

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _hardswish_mul_kernel[grid](x, y, self.multiplier, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
