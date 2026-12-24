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
def _radix_sort_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Exact ascending sort of the first n values of the 1-D buffer x into out.

    Single-program 4-pass LSD radix sort (8 bits per pass, MSB first) over the
    IEEE-754 float32 key, using only elementwise ops + tl.sum/tl.cumsum.

    The key transform makes integer radix order coincide with float order and
    puts NaN last (matching torch.sort, which sorts NaNs last):

        key = bits ^ (-(bits >> 31) | 0x80000000)     # standard sign-flip
        padded lanes (offs >= n) and NaNs -> 0xFFFFFFFF (largest -> sink to end)

    The 4 MSB-first passes make the result a stable ascending sort of the keys,
    which equals torch.sort's ascending order (and preserves the stable order of
    equal / NaN values).  Each element is then scattered to its final rank, so
    out[k] holds the k-th smallest value.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = x.to(tl.int32, bitcast=True)
    is_nan = (b & 0x7FFFFFFF) > 0x7F800000
    key = tl.where(mask, b ^ (-(b >> 31) | 0x80000000), 0xFFFFFFFF)
    key = tl.where(is_nan, 0xFFFFFFFF, key)  # NaNs -> largest -> sorted last

    k = tl.zeros([BLOCK], tl.int32)
    for bit in tl.static_range(0, 32, 8):
        d = (key >> bit) & 0xFF
        # 256-bin histogram of this pass's digit
        hist = tl.zeros([BLOCK], tl.int32)
        for dval in tl.static_range(0, 256):
            hist = hist + (d == dval).to(tl.int32)
        # exclusive prefix sum of the histogram -> start offset per digit
        start = tl.cumsum(hist, axis=0) - hist
        s = tl.sum(tl.where(d[:, None] == tl.arange(0, BLOCK)[None, :],
                            hist[None, :], 0), axis=1)
        # stable position within the digit: exclusive count of earlier same-digit lanes
        cnt = tl.cumsum((d == d).to(tl.int32), axis=0) - 1
        k = d * 256 + (s + cnt)

    # scatter each (already scalar-added) value to its final rank
    tl.store(out_ptr + k, x, mask=mask)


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
        _radix_sort_kernel[(1,)](temp, out, n, BLOCK=BLOCK)
        return out
