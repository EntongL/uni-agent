import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_lt_kernel(x_ptr, out_ptr, threshold1, threshold2, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    result = x * tl.where(x >= threshold1, 1.0, 0.0) * tl.where(x < threshold2, 1.0, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _ge_lt_kernel[grid](x, out, self.threshold1, self.threshold2, numel, BLOCK=BLOCK)
        return out
