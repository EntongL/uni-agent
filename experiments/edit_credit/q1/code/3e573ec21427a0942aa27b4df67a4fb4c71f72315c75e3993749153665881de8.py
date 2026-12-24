import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (episode-specific):  out = Identity(cumsum(x, dim=0))
#   x : (R, C) float32
#   out[i, j] = sum_{k=0..i} x[k, j]      (inclusive prefix sum down each column)
#
# One Triton program per output column.  Each program loads the R-length column
# vector, runs tl.cumsum along the row axis, and stores the inclusive result.


@triton.jit
def _cumsum_dim0_kernel(X, OUT, R, C, BLOCK_R: tl.constexpr):
    col = tl.program_id(0)                 # output column index j in [0, C)
    offs_r = tl.arange(0, BLOCK_R)         # padded row lanes
    mask_r = offs_r < R                    # guard tail rows when R not pow2

    xbase = X + col                        # &X[0, col]; element (i, col) at + i*C
    xb = xbase + offs_r * C
    vals = tl.load(xb, mask=mask_r, other=0.0)     # shape [BLOCK_R]

    inc = tl.cumsum(vals, 0)               # inclusive prefix sum along rows

    obase = OUT + col + offs_r * C
    tl.store(obase, inc, mask=mask_r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        out = torch.empty_like(x)
        BLOCK_R = int(triton.next_power_of_2(R))
        _cumsum_dim0_kernel[(C,)](x, out, R, C, BLOCK_R=BLOCK_R)
        return out
