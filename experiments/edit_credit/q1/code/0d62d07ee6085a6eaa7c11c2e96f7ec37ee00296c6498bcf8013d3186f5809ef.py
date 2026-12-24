import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_log10_kernel(x_ptr, out_ptr, n_elements, multiplier, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log10(x * multiplier)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _mul_log10_kernel[grid](x, out, n_elements, self.multiplier, BLOCK=BLOCK)
        return out
