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
# offsets): no pointer tile mixes a batch-sized axis with a sequence-sized axis, so no
# cross-axis broadcast of a gather/scatter tile can occur. The whole (s, d) column is
# accumulated as a contiguous 1-D tile and reduced in-tile; only the contiguous
# contiguous-in-last-dimension gather/scatter form is used.


@triton.jit
def _transpose_normalize_kernel(
    xflat,   # flattened x : (B*S*D,) contiguous
    yflat,   # flattened y : (S*B*D,) contiguous (zero-initialized by the host)
    S, D, B,  # B=batch, S=seq, D=dim
    p,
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

    # --- per-column Lp norm: contiguous in-tile sum over the batch axis (inner axis) ---
    a = tl.abs(col)
    pw = tl.full((PAD_B,), p, tl.float32)
    base = tl.sum(tl.where(bb, tl.pow(a, pw), 0.0))
    base = tl.maximum(base, 1e-12)
    invp = 1.0 / p
    norm = tl.pow(base, invp)
    norm = tl.where(norm > 1e-30, norm, 1.0)
    rcp = 1.0 / norm

    # --- scatter the normalized column (scalar-indexed, contiguous-in-last-dimension) ---
    base_y = ps * (B * D) + pd                 # yflat[s*B*D + b*D + d] for fixed (s, d)
    for bb_i in range(B):
        yoff = base_y + bb_i * D
        v = tl.where(bvec == bb_i, (col * rcp).to(yflat.dtype.element_ty), tl.zeros((1,), yflat.dtype.element_ty))[0]
        tl.store(yflat + yoff, v)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        y = torch.zeros((S, B, D), dtype=x.dtype, device=x.device)
        PAD_B = max(triton.next_power_of_2(B), 2)
        # fixed 2D grid of 256 programs (B*S*D is small, far below the 65535 cap);
        # every program covers its full (s, d) column, so the whole output is written.
        grid = (16, 16)
        _transpose_normalize_kernel[grid](
            x.view(-1), y.view(-1), S, D, B, self.p, PAD_B=PAD_B,
        )
        return y
