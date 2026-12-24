import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_abs_kernel(X, Y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    y = tl.abs(tl.log(x))
    tl.store(Y + offs, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _log_abs_kernel[grid](x, y, BLOCK=BLOCK)
        return y
