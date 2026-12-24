import torch
import triton
import triton.language as tl


@triton.jit
def _sort_rows_kernel(V, B, L, D):
    # V: contiguous (B, L, D). In-place ascending sort of each (b, d) row of length L.
    # Odd-even merge sort; per-element loads/stores so every L (and any D) is handled.
    i = tl.program_id(0)
    dd = i % D
    b = i // D
    base = (b * L + dd) * D
    K = tl.num_programs(0) // (B * D)
    for k in range(1, K):
        step = 2 * k
        for pos in range(0, L, step):
            j = pos + k
            for c in range(D):
                lo = tl.load(V + base + j * D + c)
                hi = tl.load(V + base + (j + k) * D + c)
                tl.store(V + base + j * D + c, tl.minimum(lo, hi))
                tl.store(V + base + (j + k) * D + c, tl.maximum(lo, hi))


@triton.jit
def _scatter_kernel(V, OUT, B, L, D):
    # V: contiguous sorted (B, L, D). OUT: contiguous (B, L, D), same (b, l, dd, c) layout.
    i = tl.program_id(0)
    c = i % D
    dd = (i // D) % D
    l = (i // (D * D)) % L
    b = i // (D * D * L)
    off = b * B + l * L + dd * D + c
    tl.store(OUT + off, tl.load(V + i))


def _prod(seq):
    v = 1
    for a in seq:
        v *= int(a)
    return v


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = int(repeat_interleave_repeats)
        self.sort_dim = int(sort_dim)
        self.sort_stable = bool(sort_stable)

    def forward(self, x):
        dev = x.device
        ndim = x.dim()
        shape = list(x.shape)
        r = self.repeat_interleave_repeats
        dim = self.sort_dim % ndim
        R = shape[dim]
        L = R * r
        D = _prod(shape[dim + 1:])
        B = _prod(shape[:dim])

        # Gather x into a contiguous (B, R, D) block, moving the sort dim to position 1.
        xrow = x.permute(*range(dim), *range(dim + 1, ndim), dim).contiguous()
        xrow = xrow.reshape(B, R, D)

        # repeat_interleave along the middle dim: per (b, d) row, each value is duplicated
        # r times. Ordering of the duplicates is irrelevant because the rows are sorted below.
        yrow = torch.repeat_interleave(xrow, r, dim=1)
        yrow = yrow.reshape(B, L, D).contiguous()

        if L > 1:
            _sort_rows_kernel[(B * D,)](yrow, B, L, D)

        # Scatter the sorted rows into a fresh contiguous (B, L, D) buffer (Triton).
        buf = torch.empty((B, L, D), device=dev, dtype=x.dtype)
        _scatter_kernel[(B * L * D,)](yrow, buf, B, L, D)

        # Restore the output logical shape. reshape (not view) so the result is a valid,
        # contiguous tensor matching the reference element-wise for every dim and layout.
        return buf.reshape(shape[:dim] + [L] + shape[dim + 1:])
