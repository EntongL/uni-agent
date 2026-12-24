import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_hardswish_kernel(x_ptr, m_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    m = tl.load(m_ptr)
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * m
    # Hardswish: x * relu6(x + 3) / 6
    r = tl.maximum(tl.minimum(y + 3.0, 6.0), 0.0)
    y = y * r / 6.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mul_hardswish_kernel[grid](x, self.multiplier, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
