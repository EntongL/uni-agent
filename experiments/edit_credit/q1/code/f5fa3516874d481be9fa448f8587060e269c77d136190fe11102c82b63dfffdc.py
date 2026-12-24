import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _poly_probe(X, Out, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + row * BLOCK + offs)
    y = x * x
    c = (1.0 - 0.49999999999999989
         + y * (0.041666666666666577
                + y * (-0.0013888888888888892
                       + y * (0.000024801587301585743
                              + y * (-0.00000027557319223985893
                                   + y * 1.5510485089886694e-9)))))
    out = tl.where(x < 0.5, c, 1.0 - c)
    tl.store(Out + row * BLOCK + offs, out)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = triton.next_power_of_2(1024)
        rows = (total + BLOCK - 1) // BLOCK
        _poly_probe[(rows,)](x, out, BLOCK=BLOCK)
        return out
