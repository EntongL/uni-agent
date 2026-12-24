import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    """Add ``scalar`` to every element of the flattened input and write the
    ascending sort back into ``out``.

    The whole vector lives in one program's register tile, so a bitonic
    sorting network (the canonical in-register Triton idiom, built from
    ``tl.minimum`` / ``tl.maximum``) yields the globally sorted result in a
    single kernel launch.  Padded lanes beyond ``n`` are masked to +inf so
    they sink to the end and never displace real data.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    x = x + scalar
    x = tl.where(mask, x, float("inf"))

    # Bitonic sort (ascending) over the BLOCK-element register vector.
    # Plain python loops are fully unrolled at trace time; the inner
    # comparisons are done with tl.minimum / tl.maximum on reshaped tiles.
    for k in range(1, tl.log2(BLOCK)):
        for j in range(k):
            for i in range(k - j):
                jk = 1 << int(k - 1 - j)
                jj = (offs & (jk - 1)) < jk
                kk = ((offs & (jk * 2 - 1)) == 0)
                cond = jj ^ kk
                a = tl.where(cond, x, tl.zeros((BLOCK,), dtype=tl.float32))
                b = tl.where(cond, tl.zeros((BLOCK,), dtype=tl.float32), x)
                a = tl.reshape(a, (BLOCK // (2 * jk), 2, jk))
                b = tl.reshape(b, (BLOCK // (2 * jk), 2, jk))
                a = tl.flip(a, axis=1)
                c = tl.minimum(a, b)
                d = tl.maximum(a, b)
                c = tl.reshape(c, (BLOCK // jk, 2, jk))
                d = tl.reshape(d, (BLOCK // jk, 2, jk))
                c = tl.flip(c, axis=1)
                cc = tl.reshape(c, (BLOCK // (2 * jk), 2, jk))
                dd = tl.reshape(d, (BLOCK // (2 * jk), 2, jk))
                x = tl.where((offs & (jk * 2 - 1)) < jk, cc, dd)

    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(n)
        _add_sort_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
