import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_hardswish_kernel(X, Y, M, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    m = tl.load(M)
    y = x * m
    # Hardswish: y * relu6(y + 3) / 6
    y = y * tl.maximum(tl.minimum(y + 3.0, 6.0), 0.0) / 6.0
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mul_hardswish_kernel[grid](x, y, self.multiplier, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
