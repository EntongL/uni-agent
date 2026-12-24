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

    Shared-memory bitonic sort.  Each program owns one tile of up to
    BLOCK_SIZE elements.  The tile is sorted entirely inside shared memory
    using the classic bitonic merge: every compare-exchange reads the two
    operands from shared memory, exchanges them, and writes them back.  Triton
    inserts the necessary memory fences around the shared store/load, so no
    explicit barrier is required.  Elements are compared by their
    order-preserving unsigned 32-bit IEEE-754 keys, so the ascending key order
    is the ascending float order.  Out-of-range lanes are padded with +inf so
    they sort to the end and are never stored.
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

    sv = tl.zeros((BLOCK_SIZE,), dtype=v.dtype)
    sv.store(v)
    sk = tl.zeros((BLOCK_SIZE,), dtype=key.dtype)
    sk.store(key)

    a = idx.to(tl.int32)
    for s in tl.static_range(1, 8):
        step = 1 << s
        half = step >> 1
        swap = (a & step) != 0
        xlo = tl.where(swap, a - half, a + half)
        xhi = tl.where(swap, a + half, a - half)

        vhi = sk.load(xhi)
        vlo = sk.load(xlo)
        vhi = tl.where(vhi < vlo, vlo, vhi)
        vlo = tl.where(vhi < vlo, vlo, vhi)
        sv.store(tl.where(swap, vhi, vlo))
        sk.store(tl.where(swap, vhi, vlo))

        vhi = sv.load(xhi)
        vlo = sv.load(xlo)
        vhi = tl.where(vhi < vlo, vlo, vhi)
        vlo = tl.where(vhi < vlo, vlo, vhi)
        sv.store(tl.where(swap, vhi, vlo))
        sk.store(tl.where(swap, vhi, vlo))

    v = sv.load(lane)
    tl.store(OUT + offs, v, mask=mask)


def _launch(x, scalar, out):
    n = out.numel()
    BLOCK = 128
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
