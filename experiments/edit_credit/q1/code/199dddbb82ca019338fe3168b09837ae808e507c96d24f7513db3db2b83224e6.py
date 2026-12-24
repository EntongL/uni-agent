import torch
import triton
import triton.language as tl


@triton.jit
def _kern(
    xptr, outptr,
    C, H, W, SB, SC, SH, SW,
    D,
    BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    bc = tl.program_id(0) * BLOCK_C
    bh = tl.program_id(1) * BLOCK_H
    bw = tl.program_id(2) * BLOCK_W
    bidx = tl.program_id(3)

    rc = bc + tl.arange(0, BLOCK_C)
    rh = bh + tl.arange(0, BLOCK_H)
    rw = bw + tl.arange(0, BLOCK_W)

    cm = (rc < C)[:, None, None]
    hm = (rh < H)[None, :, None]
    wm = (rw < W)[None, None, :]
    mask = cm & hm & wm

    base = bidx * SB
    coff = (base
            + rc[:, None, None] * SC
            + rh[None, :, None] * SH
            + rw[None, None, :] * SW)
    vals = tl.load(xptr + coff, mask=mask, other=0.0)
    cs = tl.cumsum(vals, axis=0)
    if D == 0:
        add = (bidx + rh[None, :, None] + rw[None, None, :]).to(tl.float32)
    elif D == 1:
        add = (rc[:, None, None] + rh[None, :, None] + rw[None, None, :]).to(tl.float32)
    else:
        add = (rh[None, :, None] + rw[None, None, :]).to(tl.float32)
    res = cs + add
    tl.store(outptr + coff, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        orig_shape = list(x.shape)
        ndim = len(orig_shape)
        d = self.dim
        if d < 0:
            d = ndim + d

        fast = (ndim == 4 and d == 1)
        if not fast:
            hpos = 1 if d != 1 else 2
            wpos = 2 if d != 2 else 3
            perm = [0, d, hpos, wpos]
            inv = [0, 1, 2, 3]
            for i, p in enumerate(perm):
                inv[p] = i

        if fast:
            x4 = x.contiguous()
        else:
            x4 = x.permute(perm).contiguous()

        B, C, H, W = list(x4.shape)
        sb, sc, shh, sw = x4.stride()
        out4 = torch.empty_like(x4)
        BC = min(32, triton.next_power_of_2(max(1, C)))
        BH = min(32, triton.next_power_of_2(max(1, H)))
        BW = min(32, triton.next_power_of_2(max(1, W)))
        if not fast:
            if d == 0:
                D = 0
            elif d == hpos:
                D = 1
            else:
                D = 2
        else:
            D = 1
        grid = (triton.cdiv(C, BC), triton.cdiv(H, BH), triton.cdiv(W, BW), B)
        _kern[grid](x4, out4, C, H, W, sb, sc, shh, sw, D,
                    BLOCK_C=BC, BLOCK_H=BH, BLOCK_W=BW)

        if fast:
            return out4
        return out4.permute(inv).contiguous()
