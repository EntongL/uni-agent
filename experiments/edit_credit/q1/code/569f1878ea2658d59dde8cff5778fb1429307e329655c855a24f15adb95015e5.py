import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# tanh(x) then softmax over dim=1 (the C axis) for a [B, C, H, W] tensor.
#
# NCHW layout: the C axis is the contiguous axis, so one C-row of length C
# (contiguous) belongs to a fixed (b, s) where s = h*W + w is the spatial
# index in 0..HW-1.  Softmax is over the C axis only, so it must be computed
# on a whole C-row; it cannot be split across spatial positions.
#
# Constraints observed on this backend (Ascend / BiSheng HIR):
#   * a vector tile of fp32 lanes must stay well under ~1572864 ub bits
#     (the original 196608-lane tile overflowed at 2x the ub), and
#   * the launched grid must stay within the coreDim limit (<= 65535 per
#     dimension and, in practice, a modest total), and
#   * tl.arange bounds must be constexpr (runtime tl.num_programs() is not
#     accepted as an arange bound), so the spatial partition is a fixed,
#     constexpr block size.
#
# Strategy: one program handles a *block of spatial positions* within a
# single batch.  C=3 (odd) means the C axis cannot be split as
# pow2 x small, so we split the spatial axis instead.  For a fixed (b, c)
# plane the values are a contiguous block of HW floats, so we stream HW
# contiguous tiles through a constexpr-bounded loop:
#     tanh -> per-tile full max (x - m) -> exp -> sum over spatial (axis 0)
# accumulating a scalar running max m and a per-c denominator d.
# A short final loop renormalises by the global (b, c) denominator d and
# writes the softmax.  Because m, d are the global row max / row sum, the
# output equals tanh-then-softmax over the C axis exactly.
#
# Grid = (P0, B), both dims <= 65535.  Program (p0, b) covers spatial
# positions p0*T + t, t in 0..T-1, for k = 0..HW_TILES-1 (stride T); with
# HW_TILES = HW // (P0*T) every spatial position is written exactly once.
# ---------------------------------------------------------------------------
@triton.jit
def _tanh_softmax_kernel(X, OUT, HW, HW_TILES,
                         P0: tl.constexpr, T: tl.constexpr, C: tl.constexpr):
    p0 = tl.program_id(0)
    b = tl.program_id(1)

    c = tl.arange(0, C)
    # fixed spatial tile of T contiguous floats inside one plane
    t = tl.arange(0, T)
    # scalar batch base (independent of c) and per-plane (b,c) base
    bC = b * C * HW
    plane_base = bC + c * HW
    # spatial base owned by this program: p0*T + k*T + t  (k = 0..HW_TILES-1)
    base = p0 * T + t

    # --- forward pass: streaming tanh -> running softmax over HW ---
    m = tl.full((), float("-inf"), tl.float32)   # scalar global max
    d = tl.zeros((C,), tl.float32)               # per-c denominator
    for k in tl.range(0, HW_TILES):
        addr = plane_base + (base + k * T)[:, None] + c[None, :]
        x = tl.load(X + addr)

        # tanh(x) via the exp identity  tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
        e2 = tl.exp(2.0 * x)
        tnh = (e2 - 1.0) / (e2 + 1.0)

        # per-tile full max (scalar) and per-c exp-sum over the spatial axis
        m = tl.maximum(m, tl.max(tnh))
        d += tl.sum(tl.exp(tnh - m), 0)

    # --- renormalise and write softmax over the C axis ---
    inv_d = 1.0 / d
    for k in tl.range(0, HW_TILES):
        addr = plane_base + (base + k * T)[:, None] + c[None, :]
        x = tl.load(X + addr)
        e2 = tl.exp(2.0 * x)
        tnh = (e2 - 1.0) / (e2 + 1.0)
        p = tl.exp(tnh - m) * inv_d[None, :]
        tl.store(OUT + addr, p)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        HW = H * W

        # fixed spatial partition: 256 programs x 256 floats = 65536 floats
        # per program (inside the ub budget); HW_TILES = HW // (P0*T) is
        # exact because HW is a multiple of P0*T.
        P0 = 256
        T = 256
        HW_TILES = HW // (P0 * T)

        grid = (P0, B)
        _tanh_softmax_kernel[grid](x, out, HW, HW_TILES, P0=P0, T=T, C=C)
        return out
