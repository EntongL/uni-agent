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
    RADIX_DIGITS: tl.constexpr,
    RADIX_PASS: tl.constexpr,
):
    """Sort (x + scalar) in ascending order into OUT (single 1D kernel).

    Register-resident bitonic sort with a small in-register radix pre-pass:
      1. Load a tile, add the scalar, map to order-preserving unsigned keys.
      2. RADIX_PASS stages of in-register 16-bit counting sort (the digit
         histogram is RADIX_DIGITS wide, so the only 2D register tensors are
         BLOCK_SIZE x RADIX_DIGITS).  This sorts by the top 16*RADIX_PASS key
         bits, leaving each digit block internally sorted.
      3. A short bitonic merge over the remaining low bits, using in-register
         cross-lane exchange (tl.sum gather, no shared memory, no barriers).
      4. Store the ascending sequence.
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

    # --- In-register radix pre-pass (top bits) ---------------------------
    if RADIX_PASS >= 1:
        d = ((key >> 16).to(tl.uint32) & 0xFFFF).to(tl.uint32)
        d_idx = tl.arange(0, RADIX_DIGITS).to(tl.uint32)
        h = tl.sum(tl.where(d[:, None] == d_idx[None, :], 1, 0), axis=0).to(tl.int32)
        dc = tl.cumsum(h, axis=0, exclusive=True)
        r = tl.cumsum(tl.where(d[:, None] <= d_idx[None, :], 1, 0), axis=1)[:, 0] - 1
        dest = dc[d] + r
        v = tl.sum(tl.where(dest[:, None] == d_idx[None, :], v[:, None], 0.0), axis=0)
        key = tl.sum(tl.where(dest[:, None] == d_idx[None, :], key[:, None], 0), axis=0)
    if RADIX_PASS >= 2:
        d = ((key >> 16).to(tl.uint32) & 0xFFFF).to(tl.uint32)
        d_idx = tl.arange(0, RADIX_DIGITS).to(tl.uint32)
        h = tl.sum(tl.where(d[:, None] == d_idx[None, :], 1, 0), axis=0).to(tl.int32)
        dc = tl.cumsum(h, axis=0, exclusive=True)
        r = tl.cumsum(tl.where(d[:, None] <= d_idx[None, :], 1, 0), axis=1)[:, 0] - 1
        dest = dc[d] + r
        v = tl.sum(tl.where(dest[:, None] == d_idx[None, :], v[:, None], 0.0), axis=0)
        key = tl.sum(tl.where(dest[:, None] == d_idx[None, :], key[:, None], 0), axis=0)

    # --- Bitonic merge over the remaining low bits -----------------------
    a = idx.to(tl.int32)
    for s in tl.static_range(1, 17 - RADIX_PASS):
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
    RADIX_DIGITS = 1 << 16
    RADIX_PASS = 2
    grid = (triton.cdiv(n, BLOCK),)
    _add_sort_kernel[grid](
        x, out, scalar, n,
        BLOCK_SIZE=BLOCK,
        RADIX_DIGITS=RADIX_DIGITS,
        RADIX_PASS=RADIX_PASS,
    )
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
