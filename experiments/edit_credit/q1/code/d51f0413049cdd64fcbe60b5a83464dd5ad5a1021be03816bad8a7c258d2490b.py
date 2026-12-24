import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#   x  : (N, C, H, W) contiguous float, row-major
#   y  : (N, C, H+2, W+2) contiguous float, row-major
#   y[n, c, h, w] = padding_value            if h in {0, H+1} or w in {0, W+1}
#                  = exp(x[n, c, h-1, w-1])  otherwise
#
# F.pad(x, (1, 1, 1, 1)) pads (W_left, W_right, H_left, H_right) = (1,1,1,1).
#
# Real @triton.jit kernels with tl.load/tl.store.  Exact one-element-per-lane
# kernel for bounded episode shapes; fixed-grid looping kernel (tl.num_programs)
# covers the large-elementwise / oversized-grid guidance paths.
# ---------------------------------------------------------------------------


@triton.jit
def _ep_tile(
    offs,            # int64 padded-output row-major linear indices for this tile
    padding_value,
    N, C, H, W, Ho, Wo,
    Xp, Yp,
    valid,
):
    # ---- decompose contiguous row-major (N, C, Ho, Wo) linear index ----
    w = offs % Wo
    t1 = offs // Wo
    h = t1 % Ho
    t2 = t1 // Ho
    c = t2 % C
    n = t2 // C

    interior = (h > 0) & (h < H + 1) & (w > 0) & (w < W + 1)

    # ---- input contiguous (N, C, H, W) linear index for (n, c, h-1, w-1) ----
    in_lin = n * (C * H * W) + c * (H * W) + (h - 1) * W + (w - 1)

    load_m = interior & valid
    xv = tl.load(Xp + in_lin, mask=load_m, other=0.0)
    ev = tl.exp(xv)
    pv = tl.full((), padding_value, dtype=Yp.dtype.element_ty)
    out = tl.where(interior, ev, pv)

    # output is contiguous (N, C, Ho, Wo); offs already equals its row-major idx
    tl.store(Yp + offs, out, mask=valid)


@triton.jit
def _exp_pad_exact(
    Xp, Yp,
    padding_value,
    N, C, H, W, Ho, Wo,
    NELEM,
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    valid = offs < NELEM
    _ep_tile(offs, padding_value, N, C, H, W, Ho, Wo, Xp, Yp, valid)


@triton.jit
def _exp_pad_loop(
    Xp, Yp,
    padding_value,
    N, C, H, W, Ho, Wo,
    NELEM,
    BLOCK_SIZE: tl.constexpr,
):
    pstart = tl.program_id(0).to(tl.int64)
    pstep = tl.num_programs(0).to(tl.int64)
    ntiles = (NELEM + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile in tl.range(pstart, ntiles, pstep):
        base = tile * BLOCK_SIZE
        offs = base + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        valid = offs < NELEM
        _ep_tile(offs, padding_value, N, C, H, W, Ho, Wo, Xp, Yp, valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = int(in_channels)
        self.padding_value = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        N, C, H, W = int(shp[0]), int(shp[1]), int(shp[2]), int(shp[3])
        Ho, Wo = H + 2, W + 2
        dev = x.device
        dt = x.dtype

        y = torch.empty((N, C, Ho, Wo), device=dev, dtype=dt)
        NELEM = N * C * Ho * Wo
        pv = self.padding_value

        BL = 128
        nprog_exact = (NELEM + BL - 1) // BL
        if nprog_exact > 65535:
            # oversized exact grid: use fixed looping grid (<=65535 progs)
            LG = 256 if NELEM > (65535 * 512) else 65535
            _exp_pad_loop[(LG,)](
                x, y, pv, N, C, H, W, Ho, Wo, NELEM,
                BLOCK_SIZE=(512 if LG == 256 else BL),
            )
        else:
            _exp_pad_exact[(nprog_exact,)](
                x, y, pv, N, C, H, W, Ho, Wo, NELEM, BLOCK_SIZE=BL,
            )
        return y
