import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cos_kernel(X, Y,
                    B, M, W, Wout,
                    PL, PR,
                    pv,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cb = tl.program_id(1)
    offs = cb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out = offs
    xcol = offs - PL
    mask = out < Wout
    inb = (xcol >= 0) & (xcol < W)
    val = tl.where(inb, tl.load(X + row * W + xcol, mask=inb), pv)
    tl.store(Y + row * Wout + out, tl.cos(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pl = int(padding_size[0])
        self.pr = int(padding_size[1])
        self.pv = float(padding_value)

    def forward(self, x):
        B, W = x.shape
        Wout = W + self.pl + self.pr
        y = torch.empty((B, Wout), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (B, triton.cdiv(Wout, BLOCK_SIZE))
        _pad_cos_kernel[grid](x, y, B, Wout, W, Wout, self.pl, self.pr, self.pv,
                              BLOCK_SIZE=BLOCK_SIZE)
        return y
