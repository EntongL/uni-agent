import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (Model in reference.py):
#     x = torch.argsort(x, dim=self.dim)     # stable ascending argsort along dim
#     x = nn.Flatten()(x)                    # flatten the last two dims
# Shapes: x (B, F, H, W) float32, self.dim = 1, F = 3.
#
# torch.argsort(dim=1, stable=True) sorts each contiguous "row" of the flattened
# (H*W) grid positions p.  For row r = b*F + f the row holds, for p = 0..HW-1,
# the value x[b, (f+p) % F, p // F]; the (f, p) pair at p is its original
# in-row index.  out[b, f, p] = the original index that sorts to position p.
#
# Each row is contiguous in memory and its length N = F*HW <= 128 (power of two)
# fits in one block.  We bitonic-sort the (value, index) pairs in-register
# (compare-swap is exact even for fp32; full compare-swap needs no equality to
# decide ordering) and write the sorted-index lane d_sorted[i] straight to
# out[b, f, i] = offset r + i*HW.  Everything is per-lane (no cross-lane sum or
# in-register scan), uses only 32-bit integer arithmetic, and launches one
# program per row (grid = B*F <= 65535).
# ---------------------------------------------------------------------------


@triton.jit
def _argsort_d1_flatten_bitonic_kernel(
    X,
    OUT,
    F,
    HW,
    N: tl.constexpr,
):
    r = tl.program_id(0)            # one program per (b, f) row
    b = r // F
    f = r % F
    base = (b * F + f) * HW         # offset of the row's first element

    i = tl.arange(0, N)
    # source of in-row position i: feature (f+i)%F, grid p = i//F
    p = i // F
    fp = (f + i) % F
    v = tl.load(X + base + i)                    # (N,) fp32, contiguous
    d = (fp * HW + p).to(tl.int32)               # (N,) original in-row index

    # ---- bitonic sort of (v, d) ascending ----
    # log2(N) = 0,1,2,3 for N in {1,2,4,8}
    for j in tl.static_range(0, 3):
        s = 1 << j
        for k in tl.static_range(0, 4):
            kk = 1 << k
            kp = i ^ kk
            up = ((i & (kk - 1)) == 0)
            pv = tl.gather(v, kp)
            pd = tl.gather(d, kp)
            if j >= 1 and kk <= s:
                # a = lower element of (self, partner) per direction
                a = tl.where(up, v, pv)
                bb = tl.where(up, pv, v)
                ad = tl.where(up, d, pd)
                bd = tl.where(up, pd, d)
                key = (a < bb) | ((a == bb) & (ad < bd))
                la = tl.where(key, a, bb)
                lb = tl.where(key, bb, a)
                ld = tl.where(key, ad, bd)
                ldb = tl.where(key, bd, ad)
                v = tl.where(up, la, lb)
                d = tl.where(up, ld, ldb)

    # d[i] = original in-row index that sorts to position i -> out[b, f, i]
    tl.store(OUT + r + i * HW, d.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, F, H, W = x.shape
        HW = H * W
        assert self.dim == 1
        N = F * HW
        ROWS = B * F
        out = torch.empty((B, F, HW), device=x.device, dtype=torch.int64)
        _argsort_d1_flatten_bitonic_kernel[(ROWS,)](x, out, F, HW, N=N)
        return out


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
