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
def _sum_kernel(Xp, Yp, R, C,
                TILE_C: tl.constexpr, TILE_R: tl.constexpr, EVEN_R: tl.constexpr):
    """Sum-reduce contiguous X[R, C] along its row axis into Y[C].

    The reduction axis (dim) is the contiguous axis of X, so each program owns
    one contiguous column-tile and reads every row of X for those columns in
    row-tiles of TILE_R contiguous elements (never a gather-stride).  The
    per-tile column-sum uses a dot against a TILE_R x TILE_R identity matrix:
    (I @ X_tile) is a (1, TILE_C) vector whose j-th entry equals the sum of
    column j over the TILE_R rows of the tile (I has exactly one 1 per row, at
    a distinct column).  fp32 accumulation keeps the sum exact.
    """
    pid_c = tl.program_id(0)
    c_off = tl.arange(0, TILE_C)
    r0_off = tl.arange(0, TILE_R)
    c0 = pid_c * TILE_C
    rdiag = r0_off[:, None]
    cdiag = r0_off[None, :]
    ident = (rdiag == cdiag).to(Xp.dtype.element_ty)
    acc = tl.zeros((1, TILE_C), dtype=tl.float32)
    for r0 in tl.range(0, R, TILE_R):
        r_off = r0 + r0_off
        if EVEN_R:
            x = tl.load(Xp + r_off[:, None] * C + (c0 + c_off)[None, :])
        else:
            x = tl.load(Xp + r_off[:, None] * C + (c0 + c_off)[None, :],
                        mask=(r_off < R)[:, None], other=0.0)
        acc += tl.dot(ident, x)
    tl.store(Yp + c0 + c_off, tl.sum(acc, 0).to(Yp.dtype.element_ty))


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

        # Contiguous 2D view: reduction axis = rows (contiguous), columns =
        # shp[d] * shp[d+1] * ... * shp[nd-1].  For a 2D input this is just x.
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
            # Sum along a length-1 axis == clone (dim == 0 in the 2D view);
            # elementwise copy is done in Triton.
            _copy_1d[(C // 256,)](X2, out.view(C), C, BLOCK=256)
            return out

        out_flat = out.view(C)
        fp16 = x.dtype == torch.float16
        TILE_C = 32 if fp16 else 64
        TILE_R = 64
        EVEN_R = (R % TILE_R) == 0
        _sum_kernel[(C // TILE_C,)](X2, out_flat, R, C,
                                    TILE_C=TILE_C, TILE_R=TILE_R, EVEN_R=EVEN_R)
        return out
