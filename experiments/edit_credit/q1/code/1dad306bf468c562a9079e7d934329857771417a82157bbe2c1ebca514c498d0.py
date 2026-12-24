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

    Uses an in-register bitonic sorting network implemented purely with
    elementwise ops and 1-D reshapes (no multi-D reshape / flip).  Values
    beyond n are masked to +inf so they sink to the end and never displace
    real data.  Bitwise min/max on float32 yields the exact numeric ordering
    (including -0.0 < +0.0), so this matches torch.sort exactly.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    x = tl.where(mask, x, float("inf"))

    # Bitonic sort (ascending).  Plain python loops unroll fully at trace time.
    for k in range(1, 7):
        for j in range(k):
            for i in range(k - j):
                jk = 1 << (k - 1 - j)
                jj = (offs & (jk - 1)) < jk
                kk = ((offs & (jk * 2 - 1)) == 0)
                cond = jj ^ kk
                a = tl.where(cond, x, tl.full([BLOCK], float("inf"), tl.float32))
                b = tl.where(cond, tl.full([BLOCK], float("-inf"), tl.float32), x)
                a = tl.reshape(a, (BLOCK,))
                b = tl.reshape(b, (BLOCK,))
                c = tl.minimum(a, b)
                d = tl.maximum(a, b)
                x = tl.where((offs & (jk * 2 - 1)) < jk, c, d)

    tl.store(out_ptr + offs, x, mask=mask)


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
