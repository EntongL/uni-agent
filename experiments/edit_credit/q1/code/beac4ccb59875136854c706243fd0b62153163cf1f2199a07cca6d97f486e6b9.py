import torch
import torch.nn as nn
import triton
import triton.language as tl


# Generic elementwise "flip over arbitrary dims then abs".
# Handles rank<=4 (this episode rank=4). Dims beyond real rank are padded shape=1,stride=0,flip=0.
# Output is contiguous same-shape; OUT flat index == contiguous offs. Source gathered via coords.
@triton.jit
def _flip_abs_fwd(Xp, OUTp, total_i32,
                  shp0, shp1, shp2, shp3,          # int shapes padded to rank<=4 (unused dims =1)
                  st0, st1, st2, st3,             # element-offset strides (ints)
                  f0i, f1i, f2i, f3i,             # flip bit per dim (0/1)
                  BLK_I: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLK_I
    idx = base + tl.arange(0, BLK_I).to(tl.int64)   # contiguous OUTPUT flat index
    msk = idx < total_i32

    # widen strides to int64 for exact large-offset math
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
        fd = flip_dims
        if torch.is_tensor(fd):
            fd = [int(v) for v in fd.tolist()]
        elif isinstance(fd, int):
            fd = [fd]
        else:
            fd = [int(v) for v in tuple(fd)]
        self.flip_dims = tuple(fd)

    def forward(self, x):
        rank = x.dim()
        xc = x.contiguous()
        out = torch.empty_like(xc)
        total = int(xc.numel())
        if total == 0:
            return out

        shapes_p = [1, 1, 1, 1]
        strides_p = [0, 0, 0, 0]
        fbits = [0, 0, 0, 0]
        shp_list = list(xc.shape)
        str_list = list(xc.stride())
        for d in range(rank):
            shapes_p[d] = int(shp_list[d])
            strides_p[d] = int(str_list[d])
        for fd in self.flip_dims:
            lg = fd + rank if fd < 0 else fd
            if 0 <= lg < rank and lg < 4:
                fbits[lg] = 1

        BLK_I = 256
        grid = ((total + BLK_I - 1) // BLK_I,)
        _flip_abs_fwd[grid](
            xc, out, total,
            shapes_p[0], shapes_p[1], shapes_p[2], shapes_p[3],
            strides_p[0], strides_p[1], strides_p[2], strides_p[3],
            fbits[0], fbits[1], fbits[2], fbits[3],
            BLK_I=BLK_I,
        )
        return out
