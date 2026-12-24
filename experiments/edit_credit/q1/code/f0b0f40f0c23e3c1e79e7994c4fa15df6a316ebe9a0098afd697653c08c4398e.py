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
def _stage1(Xp, Pp, R, C, TILE_C: tl.constexpr, EVEN_R: tl.constexpr):
    """Stage 1: per contiguous chunk of TILE_C columns, sum all R rows into a
    per-chunk fp32 scalar Pp[pid_c].  Pure 1D contiguous loads + scalar store;
    no 2D reduction, trans, dot, atomics or shared memory.
    """
    pid_c = tl.program_id(0)
    c0 = pid_c * TILE_C
    co = c0 + tl.arange(0, TILE_C)
    acc = tl.zeros((TILE_C,), dtype=tl.float32)
    for r in tl.range(0, R, 1):
        acc += tl.load(Xp + r * C + co).to(tl.float32)
    tl.store(Pp + pid_c, tl.sum(acc))


@triton.jit
def _stage2(Pp, Yp, NC, N, BLOCK: tl.constexpr):
    """Stage 2: fold the NC per-chunk fp32 sums into the contiguous fp16 output
    out[j] = sum_{chunk j // BLOCK} Pp[chunk].  1D contiguous loads/stores."""
    pid = tl.program_id(0)
    co = pid * BLOCK + tl.arange(0, BLOCK)
    m = co < N
    v = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in tl.range(0, NC, 1):
        idx = j * BLOCK + co
        v += tl.load(Pp + j * N + co, mask=(idx < NC * N), other=0.0)
    tl.store(Yp + co, v.to(Yp.dtype.element_ty), mask=m)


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

        TILE_C = 64
        N = C // TILE_C
        P = torch.empty(N, device=x.device, dtype=torch.float32)
        out_flat = out.view(C)
        _stage1[(N,)](X2, P, R, C, TILE_C=TILE_C, EVEN_R=(R % TILE_C) == 0)
        _stage2[(triton.cdiv(C, 64),)](P, out_flat, N, C, BLOCK=64)
        return out
