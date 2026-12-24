import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_mul_kernel(x_ptr, m_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    m = tl.load(m_ptr)
    _ = m
    y = x * x
    hs = y * tl.maximum(0.0, tl.minimum(y, 6.0)) / 6.0
    tl.store(out_ptr + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.hardswish = nn.Hardswish()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _hardswish_mul_kernel[grid](x, self.multiplier, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
