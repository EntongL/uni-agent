import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_mul_kernel(X, Y, OUT,
                          total, sf,
                          BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    for off in tl.range(start, total, step):
        offs = off + tl.arange(0, BLOCK_SIZE)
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
        sf = float(scaling_factor)
        # fixed grid of 256 programs; each loops tiles via tl.num_programs(0)
        grid = (256,)
        _unsqueeze_mul_kernel[grid](x, y, out, total, sf,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
