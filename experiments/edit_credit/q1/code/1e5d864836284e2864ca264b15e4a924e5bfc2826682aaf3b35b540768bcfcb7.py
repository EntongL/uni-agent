import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_flip_kernel(X, OUT, B, S, BLOCK_SIZE: tl.constexpr):
    # DIAGNOSTIC: pure row-reindex out[r] = x[B-1-r], identical values.
    r = tl.program_id(0)
    src = B - 1 - r
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    vals = tl.load(X + src * S + offs, mask=mask, other=0.0)
    tl.store(OUT + r * S + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(S)
        _diag_flip_kernel[(B,)](x, out, B, S, BLOCK_SIZE=BLOCK_SIZE)
        return out
