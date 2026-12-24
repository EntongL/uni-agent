import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_mul_kernel(X, Y, OUT,
                          total, sf,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    xv = tl.load(X + offs, mask=mask)
    yv = tl.load(Y + offs, mask=mask)
    ov = xv * yv * sf
    tl.store(OUT + offs, ov, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        x = torch.unsqueeze(x, dim=dim)
        y = torch.unsqueeze(y, dim=dim)
        total = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        sf = float(scaling_factor)
        _unsqueeze_mul_kernel[grid](x, y, out, total, sf,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
