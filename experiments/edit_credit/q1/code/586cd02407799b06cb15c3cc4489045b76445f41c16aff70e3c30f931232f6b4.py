import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_kernel(X, Out,
                      L, Lout,
                      BLOCK_L: tl.constexpr):
    b = tl.program_id(0)
    l0 = tl.program_id(1) * BLOCK_L

    offs = l0 + tl.arange(0, BLOCK_L)
    m = offs < Lout

    x0 = tl.load(X + b * L + offs, mask=m, other=0.0)
    x1 = tl.load(X + b * L + offs + 1, mask=m, other=0.0)

    out = (x0 + x1) * 0.5
    tl.store(Out + b * Lout + offs, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, L = x.shape
        Lout = L // 2
        x = x.contiguous()
        out = torch.empty((B, Lout), device=x.device, dtype=x.dtype)

        BLOCK_L = 64
        grid = (B, triton.cdiv(Lout, BLOCK_L))
        _avgpool1d_kernel[grid](x, out, L, Lout, BLOCK_L=BLOCK_L)
        return out
