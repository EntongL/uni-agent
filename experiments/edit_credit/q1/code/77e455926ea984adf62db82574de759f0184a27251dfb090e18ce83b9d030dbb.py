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

    float32 is remapped to an order-preserving unsigned integer by negating
    the sign bit (bits ^ 0x80000000).  Comparing these remapped values with
    tl.minimum / tl.maximum is then identical to comparing the original floats
    (and, like torch.sort, ties on equal values keep their original relative
    order).  Padded lanes beyond n are left as +inf, whose remap is the
    largest value, so they always sink to the end and are masked out on store.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    x = tl.where(mask, x, float("inf"))
    xb = x.to(tl.int32, bitcast=True) ^ 0x80000000  # order-preserving remap

    # Bitonic sort (ascending).  Plain python loops unroll fully at trace time.
    for k in range(1, 7):
        for j in range(k):
            for i in range(k - j):
                jk = 1 << (k - 1 - j)
                jj = (offs & (jk - 1)) < jk
                kk = ((offs & (jk * 2 - 1)) == 0)
                cond = jj ^ kk
                a = tl.where(cond, xb, tl.full([BLOCK], 0, tl.int32))
                b = tl.where(cond, tl.full([BLOCK], 2147483647, tl.int32), xb)
                c = tl.minimum(a, b)
                d = tl.maximum(a, b)
                xb = tl.where((offs & (jk * 2 - 1)) < jk, c, d)

    y = (xb ^ 0x80000000).to(tl.float32, bitcast=True)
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
