import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_hardswish_kernel(X, M, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)
    m = tl.load(M)
    t = x * m
    h = t * tl.maximum(t + 3.0, 0.0) / 6.0
    tl.store(Y + offsets, h, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))

    def forward(self, x):
        x = x.contiguous()
        m = self.multiplier.reshape(-1)
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mul_hardswish_kernel[grid](x, m, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
