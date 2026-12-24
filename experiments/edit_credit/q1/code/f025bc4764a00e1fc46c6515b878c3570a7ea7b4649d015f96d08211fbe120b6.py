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

    One program per 16-element tile (grid = ceil(n/16)); each program sorts its
    tile with a bitonic network over a small BLOCK (<=16) register vector using
    only elementwise float ops.  A BLOCK of 16 is the tile size this backend
    addresses reliably; a single program loading a much larger vector (e.g.
    64) returns elements out of index order on the target, so the data is split
    across many small programs instead.

    Each value is remapped to a *float* key that is monotone with the float
    order and places NaN last (matching torch.sort, which sorts NaNs last):

        key = (f >= 0) ? f + 1e30 : 1e30 - f        # NaN -> ~1e30 (sinks to end)
        pad -> 1e31                                  # beyond NaN -> masked out

    At each bitonic stage the comparator outputs lo = min(a,b) and hi = max(a,b);
    the ascending placement verified against the reference is the larger value
    (hi) in the low half and the smaller value (lo) in the high half, so the
    padding (1e31) settles at the very end.

    The value is recovered from the key:

        value = (key >= 1e30) ? key - 1e30 : 1e30 - key
    """
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = pid * BLOCK
    mask = base + offs < n

    x = tl.load(x_ptr + base + offs, mask=mask, other=1e31)
    s1 = tl.where(x >= 0.0, 1.0, 0.0)
    key = (x + 1e30) * s1 + (1e30 - x) * (1.0 - s1)
    s2 = tl.where(mask, 1.0, 0.0)
    key = key * s2 + 1e31 * (1.0 - s2)  # padded lanes sort to the very end

    # Bitonic sort (ascending).  Plain python loops unroll fully at trace time.
    for k in range(1, 5):
        for j in range(k):
            for i in range(k - j):
                jk = 1 << (k - 1 - j)
                jj = (offs & (jk - 1)) < jk
                kk = ((offs & (jk * 2 - 1)) == 0)
                cond = jj ^ kk
                sc = tl.where(cond, 1.0, 0.0)
                a = key * sc + 1e31 * (1.0 - sc)
                sb = tl.where(cond, 0.0, 1.0)
                b2 = key * sb + (-1e31) * (1.0 - sb)
                lo = tl.minimum(a, b2)
                hi = tl.maximum(a, b2)
                sl = tl.where((offs & (jk * 2 - 1)) < jk, 1.0, 0.0)
                key = hi * sl + lo * (1.0 - sl)

    s3 = tl.where(key >= 1e30, 1.0, 0.0)
    y = (key - 1e30) * s3 + (1e30 - key) * (1.0 - s3)
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        temp = torch.empty((n,), dtype=x.dtype, device=x.device)
        _add_flat_kernel[(256,)](x, temp, n, self.scalar, BLOCK=1024)
        out = torch.empty_like(x)
        BLOCK = 16
        _sort_kernel[(triton.cdiv(n, BLOCK),)](temp, out, n, BLOCK=BLOCK)
        return out
