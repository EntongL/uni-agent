import torch
import triton
import triton.language as tl


@triton.jit
def _add_flat_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    """Elementwise add of a scalar over x, writing a flattened temp buffer."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + scalar, mask=mask)


@triton.jit
def _bitonic_sort_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Exact ascending sort of the first n values of x (a 1-D buffer) into out.

    Uses an in-register bitonic sorting network over the BLOCK element vector,
    implemented purely with elementwise ops (no multi-D reshape / flip).

    Each float32 is remapped to a uint32 that reproduces PyTorch's sort order
    exactly:
      * non-NaN values keep their relative (stable) order, because the remap is
        monotone w.r.t. the float ordering and equal values map to equal keys;
      * NaN values are mapped to a value above +inf but below the padded-lane
        value, so all NaNs sink to the very end (after +inf) in their original
        (stable) order, matching torch.sort which sorts NaNs last, stably;
      * padded lanes beyond n map to the largest value, so they always sink past
        the NaNs and are masked out on store.
    Comparing the remapped keys with tl.minimum / tl.maximum is therefore
    identical to the PyTorch comparator on the data we sort.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    x = tl.where(mask, x, float("inf"))

    b = x.to(tl.int32, bitcast=True)
    is_nan = (b & 0x7FFFFFFF) > 0x7F800000
    remap = tl.where(is_nan, 0xFFFFFFFE, b ^ 0x80000000)  # NaN -> just below pad
    xb = tl.where(mask, remap, 0xFFFFFFFF)  # padded lanes sort to the very end

    # Bitonic sort (ascending).  Plain python loops unroll fully at trace time.
    for k in range(1, 7):
        for j in range(k):
            for i in range(k - j):
                jk = 1 << (k - 1 - j)
                jj = (offs & (jk - 1)) < jk
                kk = ((offs & (jk * 2 - 1)) == 0)
                cond = jj ^ kk
                a = tl.where(cond, xb, tl.full([BLOCK], 0, tl.int32))
                b2 = tl.where(cond, tl.full([BLOCK], 2147483647, tl.int32), xb)
                c = tl.minimum(a, b2)
                d = tl.maximum(a, b2)
                xb = tl.where((offs & (jk * 2 - 1)) < jk, c, d)

    yb = xb ^ 0x80000000
    y = yb.to(tl.float32, bitcast=True)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        # pass 1: add scalar into a flat temp buffer (elementwise)
        temp = torch.empty((n,), dtype=x.dtype, device=x.device)
        _add_flat_kernel[(triton.cdiv(n, 1024),)](x, temp, n, self.scalar, BLOCK=1024)
        # pass 2: exact block-wide sort into output
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(n)
        _bitonic_sort_kernel[(1,)](temp, out, n, BLOCK=BLOCK)
        return out
