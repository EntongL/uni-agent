import torch
import triton
import triton.language as tl


@triton.jit
def _copy_1d(Src, Dst, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    tl.store(Dst + off, tl.load(Src + off, mask=m), mask=m)


@triton.jit
def _copy_2d(Src, Dst, R, C, TILE_R: tl.constexpr, TILE_C: tl.constexpr):
    """Elementwise copy of contiguous Src[R, C] -> Dst[R, C] (used for the
    dim==0 length-1-axis clone, which is a contiguous row-to-row copy)."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_r * TILE_R + tl.arange(0, TILE_R)
    c = pid_c * TILE_C + tl.arange(0, TILE_C)
    m = (r < R)[:, None] & (c < C)[None, :]
    v = tl.load(Src + r[:, None] * C + c[None, :], mask=m)
    tl.store(Dst + r[:, None] * C + c[None, :], v, mask=m)


@triton.jit
def _sum_kernel(Xp, Yp, R, C,
                TILE_C: tl.constexpr, TILE_R: tl.constexpr, EVEN_R: tl.constexpr):
    """Sum-reduce contiguous X[R, C] along its row axis into Y[C].

    Each program owns one contiguous column-tile.  It loads a (TILE_R, TILE_C)
    tile of contiguous elements and reduces each ROW over the contiguous last
    axis with tl.sum(x, 1) -> (TILE_R,), accumulating every tile row into the
    fp32 output tile.  The output tile (TILE_R, TILE_C) is written to the
    contiguous rows [0, TILE_R) of Yp via a broadcasted 2D index (no trans,
    no dot, no strided gather).  All loads and the store are contiguous.
    """
    pid_c = tl.program_id(0)
    c0 = pid_c * TILE_C
    c_off = c0 + tl.arange(0, TILE_C)
    r_off = tl.arange(0, TILE_R)
    acc = tl.zeros((TILE_R, TILE_C), dtype=tl.float32)
    for r0 in tl.range(0, R, TILE_R):
        rr = r0 + r_off
        if EVEN_R:
            x = tl.load(Xp + rr[:, None] * C + c_off[None, :])
        else:
            x = tl.load(Xp + rr[:, None] * C + c_off[None, :],
                        mask=(rr < R)[:, None], other=0.0)
        rowsum = tl.sum(x, 1)                              # (TILE_R,) fp32
        acc += rowsum[:, None]                             # broadcast (TILE_R,1)->(TILE_R,TILE_C)
    tl.store(Yp + r_off[:, None] * C + c_off[None, :], acc.to(Yp.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        d = (self.dim % nd) if nd > 0 else 0
        shp = list(x.shape)
        out_shape = shp[:d] + shp[d + 1:]

        if nd == 2:
            X2 = x
        else:
            R = int(torch.prod(torch.tensor(shp[:d])).item()) if d > 0 else 1
            C = int(torch.prod(torch.tensor(shp[d:])).item())
            X2 = x.view(R, C)
        R, C = X2.shape[0], X2.shape[1]

        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        if R == 0:
            return out
        if C == 1:
            return x.clone()
        if R == 1:
            _copy_2d[(triton.cdiv(R, 32), triton.cdiv(C, 32))](
                X2, out.view(R, C), R, C, TILE_R=32, TILE_C=32)
            return out

        out_flat = out.view(C)
        TILE_C = 64
        TILE_R = 64
        EVEN_R = (R % TILE_R) == 0
        _sum_kernel[(C // TILE_C,)](X2, out_flat, R, C,
                                    TILE_C=TILE_C, TILE_R=TILE_R, EVEN_R=EVEN_R)
        return out
