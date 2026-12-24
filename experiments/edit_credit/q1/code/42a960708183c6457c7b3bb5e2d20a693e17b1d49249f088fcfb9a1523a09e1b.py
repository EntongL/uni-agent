import torch
import triton
import triton.language as tl


# Reference operator:
#   xy = meshgrid(x, y, indexing="ij"); stack(-1); view(-1, 2); softmax(dim=0)
# Row r = i*Ny + j holds [x[i], y[j]].  Softmax is taken over all R=Nx*Ny rows,
# independently per output column.
#   col0[r] uses value x[r // Ny];  col1[r] uses value y[r % Ny]
# Normalizers:
#   max0 = max(x);  den0 = Ny * sum_i exp(x[i]-max(x))
#   max1 = max(y);  den1 = Nx * sum_j exp(y[j]-max(y))


@triton.jit
def _stats_kernel(X, Y, NX, NY, STATS, BLK_RED: tl.constexpr):
    # STATS layout: [mx, sx, my, sy]
    # sx = sum_i exp(x[i]-mx) ; sy = sum_j exp(y[j]-my)
    mx = float("-inf")
    my = float("-inf")
    for off in range(0, NX, BLK_RED):
        idx = off + tl.arange(0, BLK_RED)
        msk = idx < NX
        v = tl.load(X + idx, mask=msk, other=float("-inf"))
        mx = tl.maximum(mx, tl.max(v))
    for off in range(0, NY, BLK_RED):
        idx = off + tl.arange(0, BLK_RED)
        msk = idx < NY
        v = tl.load(Y + idx, mask=msk, other=float("-inf"))
        my = tl.maximum(my, tl.max(v))

    sx = 0.0
    for off in range(0, NX, BLK_RED):
        idx = off + tl.arange(0, BLK_RED)
        msk = idx < NX
        v = tl.load(X + idx, mask=msk, other=float("-inf"))
        e = tl.where(msk, tl.exp(v - mx), 0.0)
        sx += tl.sum(e)
    sy = 0.0
    for off in range(0, NY, BLK_RED):
        idx = off + tl.arange(0, BLK_RED)
        msk = idx < NY
        v = tl.load(Y + idx, mask=msk, other=float("-inf"))
        e = tl.where(msk, tl.exp(v - my), 0.0)
        sy += tl.sum(e)

    tl.store(STATS + 0, mx)
    tl.store(STATS + 1, sx)
    tl.store(STATS + 2, my)
    tl.store(STATS + 3, sy)


@triton.jit
def _scatter_softmax_kernel(X, Y, OUT, NX, NY, STATS, R, BLK_R: tl.constexpr):
    base = tl.program_id(0) * BLK_R
    rows = base + tl.arange(0, BLK_R)
    msk = rows < R
    i = rows // NY            # index into x
    j = rows - i * NY         # == rows % NY, index into y

    mx = tl.load(STATS + 0)
    sx = tl.load(STATS + 1)
    my = tl.load(STATS + 2)
    sy = tl.load(STATS + 3)

    xi_m = tl.load(X + i, mask=msk, other=0.0)
    yj_m = tl.load(Y + j, mask=msk, other=0.0)

    den0 = tl.cast(NY, tl.float32) * sx
    den1 = tl.cast(NX, tl.float32) * sy

    o0 = tl.exp(xi_m - mx) / den0
    o1 = tl.exp(yj_m - my) / den1

    tl.store(OUT + rows * 2 + 0, o0, mask=msk)
    tl.store(OUT + rows * 2 + 1, o1, mask=msk)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.reshape(-1).to(torch.float32)
        y = y.reshape(-1).to(torch.float32)
        Nx = x.numel()
        Ny = y.numel()
        R = Nx * Ny
        dev = x.device

        BLK_RED = 32
        stats = torch.empty((4,), device=dev, dtype=torch.float32)
        _stats_kernel[(1,)](x, y, Nx, Ny, stats, BLK_RED=BLK_RED)

        out = torch.empty((R, self.dim), device=dev, dtype=torch.float32)
        BLK_R = 32
        grid = (triton.cdiv(R, BLK_R),)
        _scatter_softmax_kernel[grid](x, y, out, Nx, Ny, stats, R, BLK_R=BLK_R)
        return out
