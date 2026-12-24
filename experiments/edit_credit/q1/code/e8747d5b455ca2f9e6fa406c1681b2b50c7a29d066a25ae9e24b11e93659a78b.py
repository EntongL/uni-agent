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
    ge_mask = x >= threshold1
    lt_mask = x < threshold2
    result = x * ge_mask.to(x.dtype) * lt_mask.to(x.dtype)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(numel, BLOCK),)
        _ge_lt_kernel[grid](x, out, self.threshold1, self.threshold2, numel, BLOCK=BLOCK)
        return out
