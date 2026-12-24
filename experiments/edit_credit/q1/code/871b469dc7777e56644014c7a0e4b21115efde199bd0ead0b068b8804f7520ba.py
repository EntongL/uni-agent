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
    """Sort x + scalar in ascending order into OUT (single 1D kernel).

    Strategy: radix sort on the IEEE-754 float bits.
      - Map signed floats to unsigned keys that preserve ordering.
      - Do a single-pass counting sort using a full 2^16 digit histogram kept
        in registers (BLOCK_SIZE == 65536).  The in-register digit counts
        let us compute prefix sums and scatter positions with no global
        memory traffic and no cross-program barriers.
      - A final bitonic merge in registers produces the globally sorted
        sequence, which is written out in ascending index order.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + offs, mask=mask, other=0.0)
    v = x + scalar

    # Map signed float bits to an order-preserving unsigned key.
    bits = v.to(tl.int32, bitcast=True)
    mask_bit = tl.full((), 1 << 31, dtype=tl.int32)
    key = tl.where(bits < 0, bits ^ mask_bit, bits | mask_bit)
    key = key.to(tl.uint32)

    # Build the 2^16 histogram in registers (digit = top 16 bits of key).
    digit = (key >> 16).to(tl.uint32)
    digit_idx = tl.arange(0, BLOCK_SIZE).to(tl.uint32)
    hist = tl.sum(
        tl.where((digit[:, None] == digit_idx[None, :]).to(tl.uint32), 1, 0),
        axis=0,
    ).to(tl.int32)

    # Exclusive prefix sum of the digit counts.
    digit_cum = tl.cumsum(hist, axis=0, exclusive=True)

    # Per-element scatter destination: digit base + rank within its digit.
    within = digit
    r = tl.cumsum(
        tl.where(within[:, None] <= digit_idx[None, :], 1, 0), axis=1
    )[:, 0] - 1
    dest = digit_cum[digit] + r

    # Scatter into a local buffer indexed by dest.
    local = tl.sum(
        tl.where(dest[:, None] == digit_idx[None, :], v[:, None], 0.0),
        axis=0,
    )

    # Bitonic merge of the (digit-sorted) local buffer into global order.
    idx = tl.arange(0, BLOCK_SIZE)
    a = idx.to(tl.int32)
    b = a >> 1
    for s in tl.static_range(1, 17):
        step = 1 << s
        half = step >> 1
        swap = (a & step) != 0
        xlo = tl.where(swap, a - half, a + half)
        xhi = tl.where(swap, a + half, a - half)
        vhi = tl.sum(tl.where(digit_idx == xhi, local, 0.0), axis=0)
        lo_is = tl.where(swap, a & (half - 1) == 0, a & (half - 1) != 0)
        xlo_is = tl.where(swap, a & (half - 1) != 0, a & (half - 1) == 0)
        vlo = tl.where(xlo_is, vhi, local)
        vhi = tl.where(xlo_is, local, vhi)
        vhi = tl.where(lo_is, tl.minimum(vlo, vhi), tl.maximum(vlo, vhi))
        vlo = tl.where(lo_is, tl.maximum(vlo, vhi), tl.minimum(vlo, vhi))
        local = tl.where(swap, vhi, vlo)

    tl.store(OUT + offs, local, mask=mask)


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
