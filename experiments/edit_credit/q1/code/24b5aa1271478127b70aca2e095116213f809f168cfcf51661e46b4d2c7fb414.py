import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, Out,
                      B, W, OW,
                      padL, padR, pv,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    j = offs + padL
    inb = (j >= 0) & (j < W)
    xv = tl.load(X + row * W + j, mask=inb, other=0.0)
    xv = tl.where(inb, xv, pv)
    y = tl.cos(xv)
    tl.store(Out + row * OW + offs, y, mask=offs < OW)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.padL = int(padding_size[0])
        self.padR = int(padding_size[1])
        self.pv = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        B, W = x.shape
        OW = W + self.padL + self.padR
        out = torch.empty((B, OW), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(OW)
        _pad1d_cos_kernel[(B,)](
            x, out,
            B, W, OW,
            self.padL, self.padR, self.pv,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
