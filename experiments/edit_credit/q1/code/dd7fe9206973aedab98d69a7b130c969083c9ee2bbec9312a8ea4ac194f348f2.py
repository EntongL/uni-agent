import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_slab_partial_kernel(
    X,            # input base pointer, shape (B, C, H, W) contiguous
    PSUM,         # out partial per (b, c) sum, shape (B, C)
    PSQ,          # out partial per (b, c) sum of squares, shape (B, C)
    B, C, H, W,   # dims
    SLAB_TILE: tl.constexpr,
    TILE: tl.constexpr,
):
    # gridDim = (C, B). Program (c, b) owns one channel slab, contiguous over
    # H*W (floats), and writes its exact (b, c) partial sum / sum-of-squares.
    c = tl.program_id(0)
    b = tl.program_id(1)

    slab = (b * C + c) * (H * W)
    total = H * W

    offs = tl.arange(0, TILE)
    s_acc = 0.0
    sq_acc = 0.0
    for start in range(0, total, SLAB_TILE):
        m = (start + offs) < total
        xf = tl.load(X + slab + start + offs, mask=m, other=0.0).to(tl.float32)
        s_acc += tl.sum(xf)
        sq_acc += tl.sum(xf * xf)

    tl.store(PSUM + b * C + c, s_acc)
    tl.store(PSQ + b * C + c, sq_acc)


@triton.jit
def _gn_reduce_kernel(
    PSUM,         # in partial per (b, c) sum, shape (B, C)
    PSQ,          # in partial per (b, c) sum of squares, shape (B, C)
    SUM,          # out per-channel sum, shape (C,)
    SQSUM,        # out per-channel sum of squares, shape (C,)
    B, C, H, W,   # dims
    T: tl.constexpr,
):
    # gridDim = (C,). Program c sums its B partials (b*stride). Exact, no atomics.
    c = tl.program_id(0)
    total = H * W

    offs = tl.arange(0, T)
    s_acc = 0.0
    sq_acc = 0.0
    for base in range(0, B, T):
        m = (base + offs) < B
        sb = tl.load(PSUM + c + (base + offs) * C, mask=m, other=0.0)
        qb = tl.load(PSQ + c + (base + offs) * C, mask=m, other=0.0)
        s_acc += tl.sum(sb)
        sq_acc += tl.sum(qb)

    tl.store(SUM + c, s_acc)
    tl.store(SQSUM + c, sq_acc)


@triton.jit
def _gn_apply_kernel(
    X,            # input base pointer, shape (B, C, H, W) contiguous
    SUM,          # per-channel sum, shape (C,)
    SQSUM,        # per-channel sum of squares, shape (C,)
    WGT,          # weight, shape (C)
    BIAS,         # bias, shape (C)
    B, C, H, W,   # dims
    eps,
    AFFINE: tl.constexpr,
    TILE: tl.constexpr,
):
    # gridDim = (B, TILES_PER_ROW). A row is a fixed b-slice [b,0:H,W],
    # contiguous over C*H*W. Each program handles one contiguous tile of the
    # row, looping its own contiguous slices (no cross-program writes).
    b = tl.program_id(0)
    tile = tl.program_id(1)

    row0 = b * (C * H * W)
    start0 = tile * (C * H * W)
    end0 = start0 + (C * H * W)
    total = H * W

    offs = tl.arange(0, TILE)
    for s in range(start0, end0, TILE):
        c = s // total
        m = (s % total) + offs < total
        g = row0 + s + offs
        xf = tl.load(X + g, mask=m, other=0.0).to(tl.float32)

        sm = tl.load(SUM + c)
        sqm = tl.load(SQSUM + c)
        mean = sm / total
        var = (sqm / total) - (mean * mean)
        rstd = 1.0 / tl.sqrt(var + eps)

        if AFFINE:
            w = tl.load(WGT + c)
            bb = tl.load(BIAS + c)
        else:
            w = 1.0
            bb = 0.0

        y = (xf - mean) * rstd * w + bb
        tl.store(X + g, y.to(X.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.weight = None
            self.bias = None

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        total = H * W
        dev = x.device

        PSUM = torch.empty((B, C), device=dev, dtype=torch.float32)
        PSQ = torch.empty((B, C), device=dev, dtype=torch.float32)
        SUM = torch.empty((C,), device=dev, dtype=torch.float32)
        SQSUM = torch.empty((C,), device=dev, dtype=torch.float32)

        T = 256          # tile lanes
        SPT = 256        # tiles per slab (SLAB_TILE = 65536)
        RPT = 256        # tiles per row (ROW_TILE = 65536)
        TILES_PER_ROW = (C * total) // RPT
        assert TILES_PER_ROW * RPT == C * total

        _gn_slab_partial_kernel[(C, B)](
            x, PSUM, PSQ, B, C, H, W,
            SLAB_TILE=SPT * T, TILE=T, num_warps=1,
        )
        _gn_reduce_kernel[(C, 1)](
            PSUM, PSQ, SUM, SQSUM, B, C, H, W, T=T, num_warps=1,
        )
        _gn_apply_kernel[(B, TILES_PER_ROW)](
            x, SUM, SQSUM,
            self.weight if self.affine else x,
            self.bias if self.affine else x,
            B, C, H, W, self.eps,
            AFFINE=self.affine, TILE=T, num_warps=1,
        )
        return x
