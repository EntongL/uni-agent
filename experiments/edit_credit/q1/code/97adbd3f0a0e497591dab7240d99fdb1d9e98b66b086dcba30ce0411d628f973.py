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
    # Each program: a BLOCK_I x BLOCK_J tile at (i0, j0) for batch row b.
    # out[b, i*H + j] = sigmoid(X[b, i, j]) * X[b, i + C2, j]
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    b = tl.program_id(2)

    oi = pi * BLOCK_I + tl.arange(0, BLOCK_I)
    oj = pj * BLOCK_J + tl.arange(0, BLOCK_J)
    mi = oi < C2
    mj = oj < H
    mask = mi[:, None] & mj[None, :]

    # 2D address tensors
    # left:  X[(b*C + oi)*H + oj]
    base_l = (b * C + oi)[:, None] * H + oj[None, :]
    base_r = (b * C + oi + C2)[:, None] * H + oj[None, :]

    lv = tl.load(Xptr + base_l, mask=mask)
    rv = tl.load(Xptr + base_r, mask=mask)

    res = tl.sigmoid(lv) * rv

    # out index within batch row: oi*H + oj  (shape BLOCK_I x BLOCK_J)
    oidx = (oi * H)[:, None] + oj[None, :]
    optr = Op + b * OI + oidx
    tl.store(optr, res, mask=mask)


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

        # choose power-of-two blocks
        def pow2_div_or_below(n, cap):
            mm = min(cap, n)
            e = mm.bit_length() - 1
            for ee in range(e, -1, -1):
                cc = 1 << ee
                if n % cc == 0:
                    return cc
            return 1

        # We want full cover; use blocks that divide dims to avoid mask waste, but mask handles remainder.
        # Pick BLOCK_J dividing H, BLOCK_I dividing C2, each pow2, capped.
        BLOCK_J = pow2_div_or_below(H, 128)
        BLOCK_I = pow2_div_or_below(C2, 32)
        # ensure at least 1
        BLOCK_I = max(BLOCK_I, 1)
        BLOCK_J = max(BLOCK_J, 1)

        ni = triton.cdiv(C2, BLOCK_I)
        nj = triton.cdiv(H, BLOCK_J)
        grid = (ni, nj, B)
        _glu_flatten_2d[grid](x, out, C, H, C2, OI,
                              BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
