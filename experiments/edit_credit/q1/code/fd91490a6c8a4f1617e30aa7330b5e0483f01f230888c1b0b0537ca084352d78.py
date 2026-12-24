import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, y_ptr,
    C, H, W, H2, W2,
    PT, PL,
    SRC_STRIDE_CH, SRC_STRIDE_R,
    DST_STRIDE_CH, DST_STRIDE_R,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_rc = tl.program_id(1)

    b = pid_bc // C
    ch = pid_bc % C
    cr = pid_rc // BLOCK_C
    cc = pid_rc % BLOCK_C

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
    xoff = ((b * C + ch) * SRC_STRIDE_CH + srr) * SRC_STRIDE_R + scc

    load_mask = valid & in_src
    xv = tl.load(x_ptr + xoff, mask=load_mask, other=0.0)
    # exact sign of fp32: -1 if < 0, +1 if > 0, +0 if == 0
    sv = tl.where(xv < 0.0, -1.0, tl.where(xv > 0.0, 1.0, 0.0))
    sv = tl.where(load_mask, sv, 0.0)   # padding -> exactly +0

    yoff = ((b * C + ch) * DST_STRIDE_CH + r[:, None]) * DST_STRIDE_R + col[None, :]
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

        # One (batch, channel) plane per program-row; tile the plane with
        # (BLOCK_R, BLOCK_C).  BLOCK_R*BLOCK_C is large enough that the NPU
        # per-core work volume stays under the 65535 cap, while the two grid
        # axes (B*C and cdiv(H2,BR)*cdiv(W2,BC)) both stay <= 65535.
        BR = 16
        BC = 12
        nr = triton.cdiv(H2, BR)
        nc = triton.cdiv(W2, BC)

        grid = (B * C, nr * nc)

        _pad_sign_kernel[grid](
            x, y,
            C, H, W, H2, W2,
            pt, pl,
            x.stride(1), x.stride(2),
            y.stride(1), y.stride(2),
            BLOCK_R=BR, BLOCK_C=BC,
        )
        return y
