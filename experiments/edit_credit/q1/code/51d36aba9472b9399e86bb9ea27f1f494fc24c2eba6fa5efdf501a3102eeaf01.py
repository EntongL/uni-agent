import torch
import torch.nn as nn
import triton
import triton.language as tl


# Generic elementwise "flip over arbitrary dims then abs".
# Rank<=4 handled; dims beyond real rank padded shape=1,stride=0,flip=0 (no-op).
# Output contiguous same-shape; OUT flat index == contiguous offs. Source gathered via coords.
@triton.jit
def _flip_abs_fwd(Xp, OUTp, total_i32,
                  shp0, shp1, shp2, shp3,          # int shapes padded to rank<=4 (unused dims =1)
                  st0, st1, st2, st3,             # element-offset strides (ints)
                  f0i, f1i, f2i, f3i,             # flip bit per dim (0/1)
                  BLK_I: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLK_I
    idx = base + tl.arange(0, BLK_I).to(tl.int64)   # contiguous OUTPUT flat index
    msk = idx < total_i32

    ST0 = tl.cast(st0, tl.int64); ST1 = tl.cast(st1, tl.int64)
    ST2 = tl.cast(st2, tl.int64); ST3 = tl.cast(st3, tl.int64)
    H0 = tl.cast(shp0, tl.int64); H1 = tl.cast(shp1, tl.int64)
    H2 = tl.cast(shp2, tl.int64); H3 = tl.cast(shp3, tl.int64)

    # row-major coord extraction, high logical dim (dim3) down to dim0
    r3 = idx % H3;            q3 = idx // H3
    r2 = q3 % H2;             q2 = q3 // H2
    r1 = q2 % H1;             r0 = q2 // H1

    c3 = tl.where(f3i == 1, (H3 - 1 - r3), r3)
    c2 = tl.where(f2i == 1, (H2 - 1 - r2), r2)
    c1 = tl.where(f1i == 1, (H1 - 1 - r1), r1)
    c0 = tl.where(f0i == 1, (H0 - 1 - r0), r0)

    src = c3 * ST3 + c2 * ST2 + c1 * ST1 + c0 * ST0
    val = tl.load(Xp + src, mask=msk, other=0.0)
    tl.store(OUTp + idx, tl.abs(val), mask=msk)


class ModelNew(nn.Module):
    def __init__(self, flip_dims):
        super().__init__()
        if torch.is_tensor(flip_dims):
            self._fd_raw = tuple(flip_dims.tolist())
        else:
            self._fd_raw = tuple(map(int, flip_dims))
        self.flip_dims = self._fd_raw

    def forward(self, x):
        rank = x.dim()
        xc = x.contiguous()
        out = torch.empty_like(xc)
        total = int(xc.numel())
        if total == 0:
            return out

        # canonical membership test for a non-negative logical dim d: canon(fd)==d
        # iff (d in F) [fd>=0] or ((d-rank) in F) [fd<0]; also require d < rank.
        Fset = set(self._fd_raw)
        def _hit(d):
            return int((d < rank) and ((d in Fset) or ((d - rank) in Fset)))

        fb0 = _hit(0); fb1 = _hit(1); fb2 = _hit(2); fb3 = _hit(3)

        sp0 = int(xc.shape[0]) if rank > 0 else 1
        sp1 = int(xc.shape[1]) if rank > 1 else 1
        sp2 = int(xc.shape[2]) if rank > 2 else 1
        sp3 = int(xc.shape[3]) if rank > 3 else 1
        stv = xc.stride()
        st0 = int(stv[0]) if rank > 0 else 0
        st1 = int(stv[1]) if rank > 1 else 0
        st2 = int(stv[2]) if rank > 2 else 0
        st3 = int(stv[3]) if rank > 3 else 0

        BLK_I = 256
        grid = ((total + BLK_I - 1) // BLK_I,)
        _flip_abs_fwd[grid](
            xc, out, total,
            sp0, sp1, sp2, sp3,
            st0, st1, st2, st3,
            fb0, fb1, fb2, fb3,
            BLK_I=BLK_I,
        )
        return out
