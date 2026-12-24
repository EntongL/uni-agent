import torch
import triton
import triton.language as tl


@triton.jit
def _kern(
    xptr, outptr,
    B, C, H, W,
    SB, SC, SH, SW,
    D,
    BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    bb = tl.program_id(0) * BLOCK_B
    bc = tl.program_id(1) * BLOCK_C
    bh = tl.program_id(2) * BLOCK_H
    bw = tl.program_id(3) * BLOCK_W

    rb = bb + tl.arange(0, BLOCK_B)
    rc = bc + tl.arange(0, BLOCK_C)
    rh = bh + tl.arange(0, BLOCK_H)
    rw = bw + tl.arange(0, BLOCK_W)

    bm = (rb < B)[:, None, None, None]
    cm = (rc < C)[None, :, None, None]
    hm = (rh < H)[None, None, :, None]
    wm = (rw < W)[None, None, None, :]
    mask = bm & cm & hm & wm

    off = (rb[:, None, None, None] * SB
           + rc[None, :, None, None] * SC
           + rh[None, None, :, None] * SH
           + rw[None, None, None, :] * SW)

    vals = tl.load(xptr + off, mask=mask, other=0.0)

    if D == 0:
        cs = tl.cumsum(vals, axis=0)
        add = rb[:, None, None, None].to(tl.float32)
    elif D == 1:
        cs = tl.cumsum(vals, axis=1)
        add = rc[None, :, None, None].to(tl.float32)
    elif D == 2:
        cs = tl.cumsum(vals, axis=2)
        add = rh[None, None, :, None].to(tl.float32)
    else:
        cs = tl.cumsum(vals, axis=3)
        add = rw[None, None, None, :].to(tl.float32)

    res = cs + add
    tl.store(outptr + off, res, mask=mask)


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
        perm = [0, 1, 2, 3]
        inv = [0, 1, 2, 3]
        for i, p in enumerate(perm):
            inv[p] = i

        fast = (ndim == 4 and d == 1)
        if not fast:
            B = orig_shape[0]
            C = orig_shape[d]
            hpos = 1 if d != 1 else 2
            wpos = 2 if d != 2 else 3
            H = orig_shape[hpos]
            W = orig_shape[wpos]
            perm = [0, d, hpos, wpos]
            inv = [0, 1, 2, 3]
            for i, p in enumerate(perm):
                inv[p] = i

        if fast:
            x4 = x
        else:
            x4 = x.permute(perm).contiguous()
        sh = list(x4.shape)
        B, C, H, W = sh
        out4 = torch.empty_like(x4)
        sb, sc, shh, sw = x4.stride()

        BLOCK_B = min(8, triton.next_power_of_2(max(1, B)))
        BLOCK_C = min(64, triton.next_power_of_2(max(1, C)))
        BLOCK_H = min(16, triton.next_power_of_2(max(1, H)))
        BLOCK_W = min(16, triton.next_power_of_2(max(1, W)))
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(C, BLOCK_C),
                triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _kern[grid](x4, out4, B, C, H, W, sb, sc, shh, sw, d,
                    BLOCK_B=BLOCK_B, BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)

        if fast:
            return out4
        return out4.permute(inv).contiguous()
