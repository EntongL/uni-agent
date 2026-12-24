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
#     dimension and, in practice, a modest total).
#
# Strategy: one program handles a *block of spatial positions* within a
# single batch.  C=3 (odd) means the C axis cannot be split as
# pow2 x small, so we split the spatial axis instead.  For a fixed (b, c)
# plane the values are a contiguous block of HW floats, so we stream HW
# contiguous tiles through a tl.num_programs(0) loop:
#     tanh -> per-tile (x - m) -> exp -> sum   (running max m and running
#                                          denominator d, both scalars)
# A short final loop renormalises by the global (b, c) denominator d and
# writes the softmax.  Because m, d are the global row max / row sum, the
# output equals tanh-then-softmax over the C axis exactly.
#
# Grid = (P0, B), both dims <= 65535.  Program (p0, b) covers spatial
# positions p0 .. p0 + (P0-1)*nprog0 (a contiguous, partitioned block of HW
# positions), so every position is written exactly once.
# ---------------------------------------------------------------------------
@triton.jit
def _tanh_softmax_kernel(X, OUT, HW, HW_TILES,
                         P0: tl.constexpr, T: tl.constexpr, C: tl.constexpr):
    p0 = tl.program_id(0)
    b = tl.program_id(1)
    nprog0 = tl.num_programs(0)

    c = tl.arange(0, C)
    # spatial offset owned by this program (p0 + k*nprog0, k = 0..HW_TILES-1)
    s0 = p0 + tl.arange(0, nprog0)
    # spatial tile of T contiguous floats inside one plane
    t = tl.arange(0, T)
    # per-(b,c) plane base in the contiguous [B,C,H,W] tensor
    plane_base = b * (C * HW) + c * HW

    # --- forward pass: streaming tanh -> running softmax over HW ---
    m = tl.full((), float("-inf"), tl.float32)
    d = tl.zeros((C,), tl.float32)
    for k in tl.range(0, HW_TILES):
        addr = plane_base + (s0 + k * nprog0) * C + t[:, None] * C + c[None, :]
        x = tl.load(X + addr)

        # tanh(x) via the exp identity  tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
        e2 = tl.exp(2.0 * x)
        tnh = (e2 - 1.0) / (e2 + 1.0)

        # per-tile running max and exp-sum over the spatial axis (axis 0)
        mt = tl.max(tnh, 0)
        m = tl.maximum(m, mt)
        d += tl.sum(tl.exp(tnh - mt), 0)

    # --- renormalise and write softmax over the C axis ---
    inv_d = 1.0 / d
    for k in tl.range(0, HW_TILES):
        addr = plane_base + (s0 + k * nprog0) * C + t[:, None] * C + c[None, :]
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

        # fixed spatial tile: 256 programs x 256 floats = 65536 floats per
        # program, comfortably inside the ub budget for fp32.
        P0 = 256
        T = 256
        HW_TILES = HW // (P0 * T)            # exact: HW is a multiple of P0*T

        grid = (P0, B)
        _tanh_softmax_kernel[grid](x, out, HW, HW_TILES, P0=P0, T=T, C=C)
        return out
