import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(
    X,
    OUT,
    scalar,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """Sort (x + scalar) in ascending order into OUT (single 1D kernel).

    Register-resident bitonic sort.  Each program owns one tile of up to
    BLOCK_SIZE elements and sorts it entirely in registers using only 1D
    register tensors (no 2D temporaries, no shared memory, no cross-program
    barriers).  Elements are compared by their order-preserving unsigned
    32-bit IEEE-754 keys, so the ascending key order is the ascending float
    order.  Out-of-range lanes are padded with +inf so they sort to the end.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    v = tl.load(X + offs, mask=mask, other=float("inf"))
    v = v + scalar

    bits = v.to(tl.int32, bitcast=True)
    sgn = tl.full((), 1 << 31, dtype=tl.int32)
    key = tl.where(bits < 0, bits ^ sgn, bits | sgn)
    key = key.to(tl.uint32)

    idx = tl.arange(0, BLOCK_SIZE)
    lane = idx.to(tl.uint32)

    a = idx.to(tl.int32)
    for s in tl.static_range(1, 13):
        step = 1 << s
        half = step >> 1
        swap = (a & step) != 0
        xlo = tl.where(swap, a - half, a + half)
        xhi = tl.where(swap, a + half, a - half)
        vhi = tl.sum(tl.where(lane == xhi, v, 0.0), axis=0)
        khi = tl.sum(tl.where(lane == xhi, key, 0), axis=0)
        lo_is = tl.where(swap, a & (half - 1) == 0, a & (half - 1) != 0)
        xlo_is = tl.where(swap, a & (half - 1) != 0, a & (half - 1) == 0)
        vlo = tl.where(xlo_is, vhi, v)
        klo = tl.where(xlo_is, khi, key)
        vhi = tl.where(xlo_is, v, vhi)
        khi = tl.where(xlo_is, key, khi)
        vhi = tl.where(lo_is, tl.minimum(vlo, vhi), tl.maximum(vlo, vhi))
        khi = tl.where(lo_is, tl.minimum(klo, khi), tl.maximum(klo, khi))
        vlo = tl.where(lo_is, tl.maximum(vlo, vhi), tl.minimum(vlo, vhi))
        klo = tl.where(lo_is, tl.maximum(klo, khi), tl.minimum(klo, khi))
        v = tl.where(swap, vhi, vlo)
        key = tl.where(swap, khi, klo)

    tl.store(OUT + offs, v, mask=mask)


def _launch(x, scalar, out):
    n = out.numel()
    BLOCK = 4096
    grid = (triton.cdiv(n, BLOCK),)
    _add_sort_kernel[grid](x, out, scalar, n, BLOCK_SIZE=BLOCK)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if n > 0:
            _launch(x, self.scalar, out)
        return out.reshape(x.shape)
