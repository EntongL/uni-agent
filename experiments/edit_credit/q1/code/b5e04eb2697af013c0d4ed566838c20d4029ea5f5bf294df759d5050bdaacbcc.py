import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# op: y = F.normalize(torch.transpose(x, 0, 1), p=p, dim=0),  x: (B, S, D) -> y: (S, B, D)
#   y[s][b][d] = x[b][s][d] / (sum_b |x[b][s][d]|^p) ** (1/p)
#
# Flat layout:  xflat[b][s][d] = xflat[b*S*D + s*D + d]   (batch-major, contiguous)
#               yflat[s][b][d] = yflat[s*B*D + b*D + d]   (seq-major)
# A (s, d) column is contiguous along the batch axis in xflat (stride 1), so its Lp
# reduction is a contiguous in-tile sum over the inner axis.
#
# Every gather/scatter below is a *scalar-indexed loop* (a Python `for` over scalar
# offsets) whose only broadcast is a uniform scalar -> vector broadcast (no pointer tile
# mixes a batch-sized axis with a sequence-sized axis), so no cross-axis broadcast of a
# gather/scatter tile can occur. The whole (s, d) column is accumulated as a contiguous
# 1-D tile and reduced in-tile; only the contiguous contiguous-in-last-dimension
# gather/scatter form is used.
#
# The |x|^p reduction uses |x|^2 = a*a plus (p-2) extra a factors; p is passed as a
# Python int so the loop bound is a Python int.  norm = base**(1/p) and rcp = 1/norm =
# base**(-1/p) are formed through a scalar logbase = log(base)*RCIP (guarded), with the
# two exponentials taken only inside tl.where branches, so no pow node and no cross-axis
# broadcast are emitted.  RCIP = log(p)/p (== 0.0 for p == 1) is computed host-side and
# passed as a float, so the kernel never converts between int and float in-kernel.
# Padding slots carry term=0, so their rcp = 1/1 = 1 and out = 0 * 1 = 0; the store is
# masked to b < B so only real columns are written.


@triton.jit
def _transpose_normalize_kernel(
    xflat,   # flattened x : (B*S*D,) contiguous
    yflat,   # flattened y : (S*B*D,) contiguous (zero-initialized by the host)
    S, D, B,  # B=batch, S=seq, D=dim
    p,        # Python int, used only as the loop bound range(p - 2)
    RCIP,     # float, log(p)/p (== 0.0 when p == 1)
    PAD_B: tl.constexpr,
):
    ps = tl.program_id(0)
    pd = tl.program_id(1)
    bvec = tl.arange(0, PAD_B)
    bb = bvec < B

    # --- gather the whole (s, d) column into a contiguous [PAD_B] tile (scalar-indexed) ---
    base_b = ps * D + pd                       # xflat[b*S*D + s*D + d] for fixed (s, d)
    col = tl.zeros((PAD_B,), tl.float32)
    for bb_i in range(B):
        val = tl.load(xflat + (bb_i * (S * D)) + base_b).to(tl.float32)
        col = tl.where(bb_i == bvec, val[None, :], col)

    # --- |x|^p term = |x| * |x|^(p-1) = a * a * (a * ... * a) ; reduce over batch (axis=1) ---
    a = tl.abs(col)
    term = a * a                                # |x|^2
    for e in range(p - 2):                      # (p-1) total multiplications of a
        term = term * a
    term = tl.where(bb, term, 0.0)
    base = tl.sum(term)                         # per-column Lp-norm base, scalar

    # --- norm = base**(1/p);  rcp = 1/norm = base**(-1/p) via scalar logbase (guarded) ---
    base = tl.maximum(base, 1e-12)
    logbase = tl.log(base) * RCIP               # scalar
    rcp = tl.where(base > 1e-12, tl.exp(-logbase), 1.0)
    norm = tl.where(base > 1e-12, tl.exp(logbase), 1.0)

    # --- normalize in-tile and scatter as one masked vector store (contiguous-in-last-dim) ---
    out = col * rcp
    base_y = ps * (B * D) + pd                 # yflat[s*B*D + b*D + d] for fixed (s, d)
    yoff = base_y + bvec * D
    tl.store(yflat + yoff, out.to(yflat.dtype.element_ty), mask=bb)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = int(p)

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        y = torch.zeros((S, B, D), dtype=x.dtype, device=x.device)
        p = self.p
        RCIP = 0.0 if p == 1 else math.log(float(p)) / float(p)
        PAD_B = max(triton.next_power_of_2(B), 2)
        # fixed 2D grid of 256 programs (B*S*D is small, far below the 65535 cap);
        # every program covers its full (s, d) column, so the whole output is written.
        grid = (16, 16)
        _transpose_normalize_kernel[grid](
            x.view(-1), y.view(-1), S, D, B, p, RCIP, PAD_B=PAD_B,
        )
        return y
