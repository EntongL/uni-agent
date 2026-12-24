import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_log10_kernel(x_ptr, out_ptr, n, div_scalar, log10_scalar, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log10(x / div_scalar) * log10_scalar
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, div_scalar, log10_scalar):
        super().__init__()
        self.div_scalar = div_scalar
        self.log10_scalar = log10_scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _div_log10_kernel[grid](
            x, out, n,
            self.div_scalar, self.log10_scalar,
            BLOCK=BLOCK,
        )
        return out
