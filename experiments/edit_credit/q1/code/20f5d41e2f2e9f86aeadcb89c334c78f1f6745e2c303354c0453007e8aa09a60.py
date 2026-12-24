import torch
import triton
import triton.language as tl


def _np2(n):
    p = 1
    while p < n:
        p *= 2
    return p


# R[a, b] = x_cs[b, a]  where  x_cs = cumsum(x, dim=K),  K = 1 - dim2
# x has shape (R0, C).  x_cs has shape (R0, C).  R has shape (C, R0).
#
# For K == 1 (cumsum along x dim1, the C / column axis):
#   x_cs[i, j] = sum_{t<=j} x[i, t]
#   R[a, b]    = x_cs[b, a] = sum_{t<=a} x[b, t]
#   => for a fixed output row a (a indexes C), R[a, :] over b is NOT a row
#      cumsum.  Instead R[:, a] over b = cumsum along b of x[a, :].
#   So R's column a = cumsum(x[a, :], dim=0) (prefix over the C axis).
#
# For K == 0 (cumsum along x dim0, the R0 / row axis):
#   x_cs[i, j] = sum_{t<=i} x[t, j]
#   R[a, b]    = x_cs[b, a] = sum_{t<=b} x[t, a]
#   => for a fixed output column a, R[:, a] over b = cumsum(x[:, a], dim=0).
#   So R's column a = cumsum of column a of x along the row axis.
#
# In BOTH cases:  R[:, a] = prefix (over index a) applied along x's K-axis,
# read back at fixed a.  We compute it per output column a.
#
# We launch one program per output column a.  Each program loads the slice of x
# needed to form R[:, a] and writes that column.  Sizes are small (<=128), so a
# single block per column is fine and keeps the cumsum fully intra-program.
@triton.jit
def _k(x_ptr, out_ptr, R0, C, K: tl.constexpr,
       BR0: tl.constexpr, BC: tl.constexpr):
    a = tl.program_id(0)            # output column index, in [0, C)

    offs_r = tl.arange(0, BR0)      # indexes the R0 (row) axis of x
    offs_c = tl.arange(0, BC)       # indexes the C (col) axis of x
    mask_r = offs_r < R0
    mask_c = offs_c < C

    # We need R[:, a] = vector over the OTHER output index.
    # out has shape (C, R0): out[a, b], a in [0,C), b in [0,R0).
    # R[:, a] is out[a, :] over b in [0, R0).
    b = tl.arange(0, BR0)           # b indexes R0 (second out dim), length BR0
    mask_b = b < R0

    if K == 0:
        # R[a, b] = sum_{t<=b} x[t, a].  For fixed a, over b: prefix of column a.
        # load column a of x: x[t, a] for t in [0,R0)  (row axis = BR0)
        col = tl.load(x_ptr + offs_r * C + a, mask=mask_r)   # shape [BR0]
        c = tl.cumsum(col, axis=0)                            # c[b] = sum_{t<=b} x[t,a]
        tl.store(out_ptr + a * R0 + b, c, mask=mask_b)
    else:
        # R[a, b] = sum_{t<=a} x[b, t].  For fixed a, over b: each out[a,b]
        # is prefix of row b of x at column a.  Equivalent: R[:, a] where
        # out[a, b] = prefix over column of x[b, :].
        # Load row-strip x[b, t] for b in [0,R0), t in [0, a+1].  We load the
        # full row x[b, :] (C axis) and cumsum along C, then gather column a.
        # Build 2D block [BR0, BC] = x[b, t], b rows, t cols.
        base = x_ptr + offs_r[:, None] * C + offs_c[None, :]   # [BR0, BC]
        m2 = mask_r[:, None] & mask_c[None, :]
        blk = tl.load(base, mask=m2, other=0.0)                # [BR0, BC]
        cs = tl.cumsum(blk, axis=1)                            # [BR0, BC], cs[b,t]=sum_{u<=t} x[b,u]
        # want cs[b, a] for each b.  a is a scalar < C <= BC.
        vals = tl.sum(tl.where(offs_c[None, :] == a, cs, 0.0), axis=1)  # [BR0]
        tl.store(out_ptr + a * R0 + b, vals, mask=mask_b)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        d1, d2 = int(self.dim1), int(self.dim2)
        R0, C = x.shape
        # K = 1 - dim2 (the x-axis along which the cumsum effectively runs)
        K = 1 - d2
        out = torch.empty(C, R0, dtype=x.dtype, device=x.device)
        BR0 = _np2(R0)
        BC = _np2(C)
        grid = (C,)
        _k[grid](x, out, R0, C, K=K, BR0=BR0, BC=BC)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
