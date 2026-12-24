import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_addcmul_kernel(X, Y, Z, Out, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    xv = tl.load(X + offs, mask=mask)
    yv = tl.load(Y + offs, mask=mask)
    zv = tl.load(Z + offs, mask=mask)
    # x = neg(x); x = addcmul(x, y, z) -> x = (-x) + y*z
    res = -xv + yv * zv
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        z = z.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _neg_addcmul_kernel[grid](x, y, z, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
