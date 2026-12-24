import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(X, Out, HALF, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HALF
    a = tl.load(X + offs, mask=mask)
    b = tl.load(X + HALF + offs, mask=mask)
    sig = tl.sigmoid(b)
    res = a * sig
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.half = input_size // 2

    def forward(self, x):
        x = x.contiguous()
        half = self.half
        out = torch.empty((half,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(half, BLOCK_SIZE),)
        _glu_diag_kernel[grid](x, out, half, BLOCK_SIZE=BLOCK_SIZE)
        return out
