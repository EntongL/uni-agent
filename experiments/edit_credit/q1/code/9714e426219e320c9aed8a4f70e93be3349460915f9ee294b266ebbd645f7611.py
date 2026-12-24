import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_hardswish_kernel(x_ptr, m_ptr, out_ptr, m, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < m
    x = tl.load(x_ptr + offs, mask=mask)
    mval = tl.load(m_ptr)
    x = x * mval
    # Hardswish: x * relu6(x + 3) / 6
    relu6 = tl.maximum(tl.minimum(x + 3.0, 6.0), 0.0)
    res = x * relu6 / 6.0
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))

    def forward(self, x):
        out = torch.empty_like(x)
        m = x.numel()
        BLOCK_SIZE = 1024
        _mul_hardswish_kernel[(triton.cdiv(m, BLOCK_SIZE), 1, 1)](
            x, self.multiplier, out, m, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
