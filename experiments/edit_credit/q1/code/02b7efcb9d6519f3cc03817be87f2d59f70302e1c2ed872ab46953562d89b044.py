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
# Fused into a SINGLE kernel launch. Each program redundantly reduces x and y (single
# masked loads of host-sized pow2 blocks, no dynamic loops) for the normalizers, then
# scatters its tile of rows.


@triton.jit
def _fused_meshgrid_stack_softmax(X, Y, OUT, NX, NY, R,
                                  BRX: tl.constexpr, BRY: tl.constexpr, BLK_R: tl.constexpr):
    ax = tl.arange(0, BRX)
    ay = tl.arange(0, BRY)
    mxx_ax = ax < NX
    ax_my_ay = ay < NY

    xv = tl.load(X + ax, mask=mxx_ax, other=float("-inf"))
    yv = tl.load(Y + ay, mask=ax_my_ay, other=float("-inf"))

    mx = tl.max(xv)
    my = tl.max(yv)

    sx = tl.sum(tl.where(mxx_ax, tl.exp(xv - mx), 0.0))
    sy = tl.sum(tl.where(ax_my_ay, tl.exp(yv - my), 0.0))

    den0 = tl.cast(NY, tl.float32) * sx
    den1 = tl.cast(NX, tl.float32) * sy

    base = tl.program_id(0) * BLK_R
    rr = tl.arange(0, BLK_R)
    rows = base + rr
    msk_r = rows < R
    i = rows // NY
    j = rows - i * NY

    xi = tl.load(X + i, mask=msk_r, other=0.0)
    yj = tl.load(Y + j, mask=msk_r, other=0.0)

    o0 = tl.exp(xi - mx) / den0
    o1 = tl.exp(yj - my) / den1

    optr = OUT + rows * 2
    tl.store(optr + 0, o0, mask=msk_r)
    tl.store(optr + 1, o1, mask=msk_r)


def _npow2(n):
    # n >= 1 ; smallest power of two >= n
    p = 1
    while p < n:
        p <<= 1
    return p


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
        BRX = _npow2(Nx)
        BRY = _npow2(Ny)
        BLK_R = 32
        grid = (triton.cdiv(R, BLK_R),)
        _fused_meshgrid_stack_softmax[grid](x, y, out, Nx, Ny, R,
                                            BRX=BRX, BRY=BRY, BLK_R=BLK_R)
        return out
