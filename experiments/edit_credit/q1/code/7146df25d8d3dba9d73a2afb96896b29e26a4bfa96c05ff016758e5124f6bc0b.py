import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_2d(
    Xptr, Op,
    C, H, C2, OI,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    # Grid: (num_i_tiles, num_j_tiles, B)
    # GLU(a,b) = a * sigma(b); a = first half (i in [0,C2)), b = second half (i+C2).
    # out[b, i*H + j] = X[b, i, j] * sigmoid(X[b, i + C2, j])
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    b = tl.program_id(2)

    oi = pi * BLOCK_I + tl.arange(0, BLOCK_I)
    oj = pj * BLOCK_J + tl.arange(0, BLOCK_J)
    mi = oi < C2
    mj = oj < H
    mask = mi[:, None] & mj[None, :]

    base_a = (b * C + oi)[:, None] * H + oj[None, :]             # first half
    base_b = (b * C + oi + C2)[:, None] * H + oj[None, :]        # second half

    av = tl.load(Xptr + base_a, mask=mask)
    bv = tl.load(Xptr + base_b, mask=mask)

    res = av * tl.sigmoid(bv)

    oidx = (oi * H)[:, None] + oj[None, :]
    optr = Op + b * OI + oidx
    tl.store(optr, res, mask=mask)


_BI = 32
_BJ = 32


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, C, H = x.shape
        C2 = C // 2
        OI = C2 * H
        x = x.contiguous()
        out = torch.empty((B, OI), device=x.device, dtype=x.dtype)

        ni = (C2 + _BI - 1) // _BI
        nj = (H + _BJ - 1) // _BJ
        grid = (ni, nj, B)
        _glu_flatten_2d[grid](x, out, C, H, C2, OI,
                              BLOCK_I=_BI, BLOCK_J=_BJ)
        return out
