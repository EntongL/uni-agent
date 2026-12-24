import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_grid(x1, x2, out,
                B, SPLIT, D,
                BR: tl.constexpr, BB: tl.constexpr):
    # out shape (M=SPLIT+D, B). out[r, b] = x1[b, r] for r < SPLIT ; x2[b, r - SPLIT] for r >= SPLIT.
    # x1 shape (B, SPLIT) row-stride SPLIT ; x2 shape (B, D) row-stride D.
    pb = tl.program_id(0)
    pr = tl.program_id(1)
    r0 = pr * BR
    rb = pb * BB + tl.arange(0, BB)
    rl = tl.arange(0, BR)

    if (r0 + BR) <= SPLIT:
        # tile fully inside x1 region: out[r0+i, b0+j] = x1[b0+j, r0+i]
        srow = r0 + rl
        base = x1 + rb[None, :] * SPLIT + srow[:, None]
        tile = tl.load(base, mask=(srow[:, None] < SPLIT), other=0.0)
        obase = out + (r0 + rl)[:, None] * B + rb[None, :]
        tl.store(obase, tile, mask=((r0 + rl)[:, None] < SPLIT))
    elif r0 >= SPLIT:
        # tile fully inside x2 region: out[r0+i, b0+j] = x2[b0+j, r0-SPLIT+i]
        srow = (r0 - SPLIT) + rl
        base = x2 + rb[None, :] * D + srow[:, None]
        tile = tl.load(base, mask=(srow[:, None] < D), other=0.0)
        orow = r0 + rl
        obase = out + orow[:, None] * B + rb[None, :]
        tl.store(obase, tile, mask=(orow[:, None] < (SPLIT + D)))
    else:
        # straddle boundary: per-row source select
        orow = r0 + rl
        in1 = (orow < SPLIT)
        in2 = (~in1)
        m1 = in1[:, None]
        m2 = in2[:, None]
        p1 = x1 + rb[None, :] * SPLIT + orow[:, None]
        p2 = x2 + rb[None, :] * D + (orow[:, None] - SPLIT)
        v1 = tl.load(p1, mask=m1, other=0.0)
        v2 = tl.load(p2, mask=m2, other=0.0)
        val = v1 + v2
        obase = out + orow[:, None] * B + rb[None, :]
        tl.store(obase, val)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        B = x1.shape[0]
        SPLIT = x1.shape[1]
        D = x2.shape[1]
        M = SPLIT + D
        out = torch.empty((M, B), device=x1.device, dtype=x1.dtype)

        BR = 64
        BB = 32
        nbt = triton.cdiv(B, BB)
        nrt = triton.cdiv(M, BR)
        _cat_t_grid[(nbt, nrt)](x1, x2, out, B, SPLIT, D, BR=BR, BB=BB)
        return out
