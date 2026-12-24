import torch
import torch.nn as nn
import triton
import triton.language as tl


# out[b, c, d] for d in [0, L+4)
#   d in [0,2)         -> 0.0   (left pad, width 2)
#   d in [2, L+2)      -> max(0, x[b, c, d-2])
#   d in [L+2, L+4)    -> 0.0   (right pad, width 2)
@triton.jit
def _relu_pad1d_kernel(X, O, L, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = tl.program_id(1)
    offs = base + tl.arange(0, BLOCK_SIZE)
    xrow = X + row
    orow = O + row
    # left pad
    lm = offs < 2
    tl.store(orow + offs, tl.zeros([BLOCK_SIZE], dtype=X.dtype.element_ty), mask=lm)
    # valid body
    m2 = (offs >= 2) & (offs < L + 2)
    xo = tl.load(xrow + (offs - 2), mask=m2)
    tl.store(orow + offs, tl.maximum(xo, tl.zeros([BLOCK_SIZE], dtype=X.dtype.element_ty)), mask=m2)
    # right pad
    rm = offs >= L + 2
    tl.store(orow + offs, tl.zeros([BLOCK_SIZE], dtype=X.dtype.element_ty), mask=rm)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        out = torch.empty((B, C, L + 4), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 512
        grid = (B * C, (L + 4 + BLOCK_SIZE - 1) // BLOCK_SIZE)
        _relu_pad1d_kernel[(grid,)](x, out, L, BLOCK_SIZE=BLOCK_SIZE)
        return out
