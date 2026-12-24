import torch
import triton
import triton.language as tl


@triton.jit
def _radix16(v, key, digit_idx):
    """One in-register 16-bit radix stage.

    v, key : 1D register tensors of length BLOCK_SIZE (values + their 32-bit
             order-preserving keys).
    digit_idx : tl.arange(0, BLOCK_SIZE) as uint32 (the 65536 digit lanes).

    Returns the (v, key) pair sorted by the top 16 bits of key.  All work is
    register-resident; no global memory is touched.
    """
    d = (key >> 16).to(tl.uint32)

    # Exclusive prefix sum of the 2^16 digit counts (in-register).
    h = tl.sum(tl.where(d[:, None] == digit_idx[None, :], 1, 0), axis=0).to(
        tl.int32
    )
    dc = tl.cumsum(h, axis=0, exclusive=True)

    # Rank of each element within its own digit (count of same-digit elements
    # with index <= its own index).
    w = d
    r = tl.cumsum(tl.where(w[:, None] <= digit_idx[None, :], 1, 0), axis=1)[:, 0] - 1
    dest = dc[d] + r

    # Scatter values/keys into the digit-ordered local buffer.
    locv = tl.sum(tl.where(dest[:, None] == digit_idx[None, :], v[:, None], 0.0), axis=0)
    lock = tl.sum(tl.where(dest[:, None] == digit_idx[None, :], key[:, None], 0), axis=0)
    return locv, lock


@triton.jit
def _add_sort_kernel(
    X,
    OUT,
    scalar,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """Sort (x + scalar) in ascending order into OUT (single 1D kernel).

    In-register bitonic sort with a 16-bit radix pre-pass:
      1. Load the tile, add the scalar.
      2. Map signed floats to order-preserving unsigned 32-bit keys.
      3. Two 16-bit radix stages sort by the top 16 key bits, leaving each
         digit block internally sorted.
      4. A short bitonic merge (log2(B)-4 passes) finishes the global order.
      5. Store the ascending sequence.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    v = tl.load(X + offs, mask=mask, other=float("inf"))
    v = v + scalar

    # Order-preserving unsigned key from the IEEE-754 bits.
    bits = v.to(tl.int32, bitcast=True)
    sgn = tl.full((), 1 << 31, dtype=tl.int32)
    key = tl.where(bits < 0, bits ^ sgn, bits | sgn)
    key = key.to(tl.uint32)

    idx = tl.arange(0, BLOCK_SIZE)
    digit_idx = idx.to(tl.uint32)

    # Radix pre-pass: two 16-bit stages on the top bits.
    v, key = _radix16(v, key, digit_idx)
    v, key = _radix16(v, key, digit_idx)

    # Bitonic merge over the remaining low 16 bits.
    a = idx.to(tl.int32)
    b = a >> 1
    for s in tl.static_range(1, 13):
        step = 1 << s
        half = step >> 1
        swap = (a & step) != 0
        xlo = tl.where(swap, a - half, a + half)
        xhi = tl.where(swap, a + half, a - half)
        vhi = tl.sum(tl.where(digit_idx == xhi, v, 0.0), axis=0)
        khi = tl.sum(tl.where(digit_idx == xhi, key, 0), axis=0)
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
    BLOCK = 65536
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
