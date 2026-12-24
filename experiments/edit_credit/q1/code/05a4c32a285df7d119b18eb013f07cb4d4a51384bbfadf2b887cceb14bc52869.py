import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_lt_kernel(X, Y, t1, t2, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    ge = x >= t1
    lt = x < t2
    y = x * ge.to(x.dtype) * lt.to(x.dtype)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ge_lt_kernel[grid](x, y, self.threshold1, self.threshold2, total,
                            BLOCK_SIZE=BLOCK_SIZE)
        return y
