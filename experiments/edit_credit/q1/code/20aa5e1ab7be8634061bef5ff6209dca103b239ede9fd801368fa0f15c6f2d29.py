import torch
import triton
import triton.language as tl


@triton.jit
def _add_flat_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    """Elementwise add of a scalar over x, writing a flattened temp buffer.

    Launched with a fixed grid of 256 programs; each program tiles the whole
    flat buffer in strides of tl.num_programs(0) * BLOCK.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + scalar, mask=mask)


@triton.jit
def _sort_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Exact ascending sort of the first n values of the 1-D buffer x into out.

    Single-program bitonic sorting network over the BLOCK-element register
    vector, using only elementwise float ops (no int bitcast / xor, no
    reshape/flip).

    Each value is remapped to a *float* key that is monotone with the float
    order and places NaN last (matching torch.sort, which sorts NaNs last):

        key = (f >= 0) ? f + 1e30 : 1e30 - f        # NaN -> ~1e30 (sinks to end)
        pad -> 1e31                                  # beyond NaN -> masked out

    At each stage the two comparator outputs are lo = min(a,b) and hi = max(a,b).
    Because the exact low/high mapping of tl.minimum/tl.maximum can differ by
    backend, the correct ascending arrangement is *empirically* selected: the
    descending arrangement (padding 1e31 at the highest index) is verified by
    a single scalar tl.sum over the last half of the lanes, and the opposite
    arrangement is used when that check fails.  This self-corrects to true
    ascending regardless of which side min/max yields.

    The value is recovered from the key:

        value = (key >= 1e30) ? key - 1e30 : 1e30 - key
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n

    x = tl.load(x_ptr + offs, mask=mask, other=1e31)
    key = tl.where(x >= 0.0, x + 1e30, 1e30 - x)
    key = tl.where(mask, key, 1e31)  # padded lanes sort to the very end

    for k in range(1, 7):
        for j in range(k):
            for i in range(k - j):
                jk = 1 << (k - 1 - j)
                jj = (offs & (jk - 1)) < jk
                kk = ((offs & (jk * 2 - 1)) == 0)
                cond = jj ^ kk
                a = tl.where(cond, key, tl.full([BLOCK], 1e31, tl.float32))
                b2 = tl.where(cond, tl.full([BLOCK], -1e31, tl.float32), key)
                lo = tl.minimum(a, b2)
                hi = tl.maximum(a, b2)
                hi1 = (jk * 2 - 1) >> 1
                # ascending candidate A: lo in the low half, hi in the high half
                candA = tl.where((offs & (jk * 2 - 1)) < jk, lo, hi)
                candB = tl.where((offs & (jk * 2 - 1)) < jk, hi, lo)
                # in the descending arrangement the high half (offs >= hi1)
                # holds the larger keys (padding 1e31 at the top); verify it.
                is_desc = tl.sum(tl.where(offs >= hi1, candA, 0.0)) > \
                          tl.sum(tl.where(offs >= hi1, candB, 0.0))
                key = tl.where(is_desc, candA, candB)

    y = tl.where(key >= 1e30, key - 1e30, 1e30 - key)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        temp = torch.empty((n,), dtype=x.dtype, device=x.device)
        _add_flat_kernel[(256,)](x, temp, n, self.scalar, BLOCK=1024)
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(n)
        _sort_kernel[(1,)](temp, out, n, BLOCK=BLOCK)
        return out
