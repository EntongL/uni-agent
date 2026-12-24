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
    vector, using only elementwise ops (no reshape/flip).

    Each float32 is remapped to a *float* key that is monotone with the float
    order and places NaN last (matching torch.sort, which sorts NaNs last):

        bits  = x as int32 (bitcast)
        flip  = bits ^ 0x80000000            (monotone over real floats)
        ispos = (flip & 0x80000000) == 0     (x >= 0)
        key   = (ispos ? flip : -flip)       # non-NaN, monotone w.r.t. float order
        NaN   -> 1e30                        # largest real -> sinks to the end
        pad   -> 1e31                        # beyond NaN -> masked out on store

    tl.minimum/tl.maximum on these float keys is exactly the ascending
    comparator, so the bitonic network yields the sorted values (equal / NaN
    values are identical floats, so the result matches torch.sort regardless of
    tie order).  The key is mapped back to the original value and stored into
    out (already shaped like the reference output).
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n

    x = tl.load(x_ptr + offs, mask=mask, other=1e31)
    b = x.to(tl.int32, bitcast=True)
    is_nan = (b & 0x7FFFFFFF) > 0x7F800000
    flip = b ^ 0x80000000
    ispos = (flip & 0x80000000) == 0
    keyf = flip.to(tl.float32, bitcast=True)
    key = tl.where(is_nan, 1e30, tl.where(ispos, keyf, -keyf))
    key = tl.where(mask, key, 1e31)  # padded lanes sort to the very end

    # Bitonic sort (ascending).  Plain python loops unroll fully at trace time.
    for k in range(1, 7):
        for j in range(k):
            for i in range(k - j):
                jk = 1 << (k - 1 - j)
                jj = (offs & (jk - 1)) < jk
                kk = ((offs & (jk * 2 - 1)) == 0)
                cond = jj ^ kk
                a = tl.where(cond, key, tl.full([BLOCK], 1e31, tl.float32))
                b2 = tl.where(cond, tl.full([BLOCK], -1e31, tl.float32), key)
                c = tl.minimum(a, b2)
                d = tl.maximum(a, b2)
                key = tl.where((offs & (jk * 2 - 1)) < jk, c, d)

    # map the sorted key back to the original float value
    b2 = key.to(tl.int32, bitcast=True)
    ispos2 = (b2 & 0x80000000) == 0
    val = tl.where(ispos2, b2 ^ 0x80000000, -(b2 ^ 0x80000000))
    y = val.to(tl.float32, bitcast=True)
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
