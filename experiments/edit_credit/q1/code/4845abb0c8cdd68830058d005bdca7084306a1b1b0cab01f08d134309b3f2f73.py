import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_fp32(x):
    # Exact sign of a float32 value: -1 if < 0, +1 if > 0, +0 if == 0.
    # fp32 has no negative zero, so +0.0 == 0.0 is exact for zero values.
    return tl.where(x < 0.0, tl.full((), -1.0, x.dtype),
                    tl.where(x > 0.0, tl.full((), 1.0, x.dtype),
                             tl.zeros((), x.dtype)))


@triton.jit
def _pad_sign_kernel(
    x_ptr, y_ptr,
    B, C, H, W, H2, W2,
    PT, PL,
    SRC_STRIDE_B, SRC_STRIDE_CH, SRC_STRIDE_R,
    DST_STRIDE_B, DST_STRIDE_CH, DST_STRIDE_R,
    n_rc,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Work items == B * C * nr * nc. Fixed grid of programs; each loops over
    # tiles with stride num_progs (launch dim stays 256, never overflows coreDim).
    total = B * C * n_rc
    for idx in tl.range(pid, total, num_progs):
        b = idx // (C * n_rc)
        rem = idx % (C * n_rc)
        ch = rem // n_rc
        c = rem % n_rc

        cr = c // BLOCK_C
        cc = c % BLOCK_C
        r = cr * BLOCK_R + tl.arange(0, BLOCK_R)
        col = cc * BLOCK_C + tl.arange(0, BLOCK_C)

        # padded cell inside this tile (full 2-D)
        valid = (r[:, None] < H2) & (col[None, :] < W2)
        # padded cell inside the (shifted) source region (full 2-D)
        in_src = ((r[:, None] >= PT) & (r[:, None] < PT + H)
                  & (col[None, :] >= PL) & (col[None, :] < PL + W))

        # source coords for this padded cell (exact when in-source)
        sr = r[:, None] - PT
        sc = col[None, :] - PL

        # clamped, in-bounds source coords -> linear source index (never OOB)
        srr = tl.where(in_src, sr, 0)
        scc = tl.where(in_src, sc, 0)
        xoff = (b * SRC_STRIDE_B + ch * SRC_STRIDE_CH + srr) * SRC_STRIDE_R + scc

        load_mask = valid & in_src
        xv = tl.load(x_ptr + xoff, mask=load_mask, other=0.0)
        sv = _sign_fp32(xv)
        sv = tl.where(load_mask, sv, 0.0)   # padding -> exactly +0

        yoff = (b * DST_STRIDE_B + ch * DST_STRIDE_CH + r[:, None]) * DST_STRIDE_R + col[None, :]
        tl.store(y_ptr + yoff, sv, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        (pl, pr, pt, pb) = tuple(int(v) for v in value)
        self.pl = pl
        self.pr = pr
        self.pt = pt
        self.pb = pb

    def forward(self, x):
        B, C, H, W = x.shape
        pt, pb, pl, pr = self.pt, self.pb, self.pl, self.pr
        H2 = H + pt + pb
        W2 = W + pl + pr

        y = torch.empty((B, C, H2, W2), dtype=x.dtype, device=x.device)

        x = x.contiguous()
        y = y.contiguous()

        BR = 16
        BC = 16
        nr = triton.cdiv(H2, BR)
        nc = triton.cdiv(W2, BC)
        n_rc = nr * nc

        _pad_sign_kernel[(256,)](
            x, y,
            B, C, H, W, H2, W2,
            pt, pl,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            n_rc,
            BLOCK_R=BR, BLOCK_C=BC,
        )
        return y
