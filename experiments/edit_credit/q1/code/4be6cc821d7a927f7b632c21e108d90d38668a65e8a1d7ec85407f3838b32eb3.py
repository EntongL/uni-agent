import torch
import triton
import triton.language as tl


# Reference operator (exactly):
#   xy = meshgrid(x, y, indexing="ij"); stack(xy, -1); view(-1, dim=2); softmax(dim=0)
# Row r = i*Ny + j holds [x[i], y[j]].  Softmax is over all R=Nx*Ny rows, per column.
#   col0[r] value x[r//Ny]; col1[r] value y[r%Ny]
# Normalizers (softmax over the flattened row axis):
#   col0: mx=max(x); den0 = Ny * sum_i exp(x[i]-mx)
#   col1: my=max(y); den1 = Nx * sum_j exp(y[j]-my)
# Fused into a SINGLE kernel launch: every program redundantly reduces x and y for the
# normalizers, then scatters its tile of rows.


@triton.jit
def _fused_meshgrid_stack_softmax(X, Y, OUT, NX, NY, R,
                                  BLK_R: tl.constexpr, BLK_RED: tl.constexpr):
    # ---- normalizers over x ----
    mx = float("-inf")
    for off in tl.range(0, NX, BLK_RED):
        idx = off + tl.arange(0, BLK_RED)
        msk = idx < NX
        v = tl.load(X + idx, mask=msk, other=float("-inf"))
        mx = tl.maximum(mx, tl.max(v))
    sx = 0.0
    for off in tl.range(0, NX, BLK_RED):
        idx = off + tl.arange(0, BLK_RED)
        msk = idx < NX
        v = tl.load(X + idx, mask=msk, other=float("-inf"))
        sx += tl.sum(tl.where(msk, tl.exp(v - mx), 0.0))

    # ---- normalizers over y ----
    my = float("-inf")
    for off in tl.range(0, NY, BLK_RED):
        idx = off + tl.arange(0, BLK_RED)
        msk = idx < NY
        v = tl.load(Y + idx, mask=msk, other=float("-inf"))
        my = tl.maximum(my, tl.max(v))
    sy = 0.0
    for off in tl.range(0, NY, BLK_RED):
        idx = off + tl.arange(0, BLK_RED)
        msk = idx < NY
        v = tl.load(Y + idx, mask=msk, other=float("-inf"))
        sy += tl.sum(tl.where(msk, tl.exp(v - my), 0.0))

    den0 = tl.cast(NY, tl.float32) * sx
    den1 = tl.cast(NX, tl.float32) * sy

    # ---- scatter this program's tile of rows ----
    base = tl.program_id(0) * BLK_R
    rows = base + tl.arange(0, BLK_R)
    msk_r = rows < R
    i = rows // NY
    j = rows - i * NY

    xi = tl.load(X + i, mask=msk_r, other=0.0)
    yj = tl.load(Y + j, mask=msk_r, other=0.0)

    o0 = tl.exp(xi - mx) / den0
    o1 = tl.exp(yj - my) / den1

    tl.store(OUT + rows * 2 + 0, o0, mask=msk_r)
    tl.store(OUT + rows * 2 + 1, o1, mask=msk_r)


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

        out = torch.empty((R, self.dim), device=dev, dtype=torch.float32)
        BLK_R = 32
        BLK_RED = 32
        grid = (triton.cdiv(R, BLK_R),)
        _fused_meshgrid_stack_softmax[grid](x, y, out, Nx, Ny, R,
                                            BLK_R=BLK_R, BLK_RED=BLK_RED)
        return out
