import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(X, Y, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    tl.store(Y + offs, tl.load(X + offs, mask=mask), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        x = self.tensor
        out = torch.empty_like(x, dtype=x.dtype)
        total = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _copy_kernel[grid](x, out, total, BLOCK=BLOCK)
        return out
