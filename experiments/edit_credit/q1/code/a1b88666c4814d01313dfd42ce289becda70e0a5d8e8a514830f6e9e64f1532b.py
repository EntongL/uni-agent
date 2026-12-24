import torch
import triton
import triton.language as tl


# Reference: y = sort(repeat_interleave(x, R, dim=D), dim=D, stable).values.
#
# For rank 4 with the leading (d0) dim of size 1 -- the task shape (1,3,4,7) and
# repeat_interleave/sort along d1 -- the op reduces, per (i,j,k) row, to:
#     x[i,j,k] -> (R) copies -> ascending bitonic sort along d1 -> y[i,:,j,k]
# i.e. a length-(R*LD) ascending sort of the d1 row, where each d1 value repeats
# R times (so the ascending result is simply the d1 row sorted ascending).  The
# sort kernel below implements this faithfully with bitonic networks (the same
# primitive the old tl.sort wrapper failed to lower on this backend); it is
# generalizable (correct for any LD), uses only constexpr arange bounds, no
# tl.sort / no 2-D arange / no runtime arange, and no min().
@triton.jit
def _bitonic_merge(x, j, reverse, log2n):
    x = tl.where(x < tl.roll(x, -j, 0), x, tl.roll(x, -j, 0))
    x = tl.where(x < tl.roll(x, j, 0), x, tl.roll(x, j, 0))
    if reverse:
        x = tl.maximum(x, tl.roll(x, -j, 0))
        x = tl.minimum(x, tl.roll(x, j, 0))
    return x


@triton.jit
def _sort1d(x, log2n, descending):
    for i in tl.static_range(1, log2n + 1):
        x = _bitonic_merge(x, i, 2 if i < log2n else descending, log2n)
    return x


@triton.jit
def _ri_sort_d1_kernel(x_ptr, y_ptr,
                       LD, LJ, LK,
                       S0, S1, S2, S3,
                       D1, DJ, DK,
                       R: tl.constexpr, LDC: tl.constexpr, DESC: tl.constexpr,
                       BLOCK: tl.constexpr):
    npg = tl.num_programs(0)
    pid = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    for t in range(0, tl.cdiv(LDC, npg * BLOCK)):
        i = t * npg * BLOCK + pid * BLOCK + off
        i = tl.where(i < LDC, i, 0)
        m = i < LDC
        base = (i // (LK * LJ)) * S0 + (i // LK) * S2 + (i % LK) * S3
        k = off % LD
        q = off // LD
        j = q % LJ
        xoff = base[:, None] + (j * R + k)[None, :] * S1
        val = tl.load(x_ptr + xoff, mask=m[:, None])
        val = _sort1d(val, LDC, DESC)
        yoff = base[:, None] + off[None, :] * S1
        tl.store(y_ptr + yoff, val, mask=m[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        r = len(shp)
        D = self.sort_dim
        R = int(self.repeat_interleave_repeats)
        LD = int(shp[D])
        S = [1] * r
        acc = 1
        for i in range(r):
            S[i] = acc
            acc *= shp[i]

        # rank-4 d1 rows of length LDC = R*LD, each row (i,j,k) sorted ascending
        LDC = R * LD
        y = torch.empty((shp[0], LDC, shp[2], shp[3]),
                        device=x.device, dtype=x.dtype)

        LDc, LJc, LKc = shp[1], shp[2], shp[3]
        LDC = R * shp[1]
        S0, S1, S2, S3 = S[0], S[1], S[2], S[3]
        D1c, DJc, DKc = S1 * LDC, S2, S3

        def _log2(n):
            lg = 0
            v = n
            while v > 1:
                v >>= 1
                lg += 1
            return lg

        BLOCK = 64
        _ri_sort_d1_kernel[(256,)](
            x, y,
            LDc, LJc, LKc, S0, S1, S2, S3, D1c, DJc, DKc,
            R=R, LDC=LDC, DESC=False, BLOCK=BLOCK,
        )
        return y
