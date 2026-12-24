import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, y_ptr,
    H, W, H2, W2,
    PT, PL,
    SRC_STRIDE_CH, SRC_STRIDE_R,
    DST_STRIDE_CH, DST_STRIDE_R,
    n_cw,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_ch = tl.program_id(1)
    pid_w = tl.program_id(2)

    # Fold channel into the spatial tiling: each program covers one full
    # channel-plane tile (one W-tile across the whole H2 x W2 padded plane).
    # Total programs == B * H2/W2 * W2 ; every grid axis stays <= 65535,
    # which keeps the launch coreDim valid (no in-kernel loop, plain grid).
    ch = pid_ch % n_cw
    cr = pid_ch // n_cw
    cc = pid_w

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
    xoff = ((pid_b * (H * W) + ch * W) + srr) * W + scc

    load_mask = valid & in_src
    xv = tl.load(x_ptr + xoff, mask=load_mask, other=0.0)
    # exact sign of fp32: -1 if < 0, +1 if > 0, +0 if == 0
    sv = tl.where(xv < 0.0, -1.0, tl.where(xv > 0.0, 1.0, 0.0))
    sv = tl.where(load_mask, sv, 0.0)   # padding -> exactly +0

    yoff = (pid_b * (H2 * W2) + ch * W2 + r[:, None]) * W2 + col[None, :]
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
        n_r = triton.cdiv(H2, BR)
        n_cw = triton.cdiv(W2, BC)
        n_ch = C * n_r

        grid = (B, n_ch, n_cw)

        _pad_sign_kernel[grid](
            x, y,
            H, W, H2, W2,
            pt, pl,
            x.stride(1), x.stride(2),
            y.stride(1), y.stride(2),
            n_cw,
            BLOCK_R=BR, BLOCK_C=BC,
        )
        return y
