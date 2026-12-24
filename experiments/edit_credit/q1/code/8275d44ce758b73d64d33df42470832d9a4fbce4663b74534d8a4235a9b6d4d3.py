import torch
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(SRC, DST, s0, s1, s2, s3, B, R, D):
    # SRC: flat original x. DST: (B, R, D) contiguous.
    # dst element i = (b, rr, dd) reads SRC[b, rr, dd, 0].
    i = tl.program_id(0)
    dd = i % D
    rr = (i // D) % R
    b = i // (R * D)
    src_off = b * s0 + rr * s1 + dd * s2
    dst_off = i
    for c in range(D):
        tl.store(DST + dst_off, tl.load(SRC + src_off + c * s3))


@triton.jit
def _sort_rows_kernel(V, B, L, D):
    # V: (B, L, D) contiguous. In-place ascending sort of each (b, d) row of L.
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
def _unpermute_kernel(SRC, DST, d0, d1, d2, d3, B, L, D):
    # SRC: (B, L, D) contiguous sorted rows. DST: final (B, L, D, Dp) contiguous.
    i = tl.program_id(0)
    dd = i % D
    rr = (i // D) % L
    b = i // (L * D)
    src_off = i
    dst_off = b * d0 + rr * d1 + dd * d2
    for c in range(D):
        tl.store(DST + dst_off + c * d3, tl.load(SRC + src_off))


def _prod(seq):
    v = 1
    for a in seq:
        v *= int(a)
    return v


def _next_pow2(x):
    if x <= 1:
        return 1
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = int(repeat_interleave_repeats)
        self.sort_dim = int(sort_dim)
        self.sort_stable = bool(sort_stable)

    def forward(self, x):
        dev = x.device
        xflat = x.reshape(-1)
        ndim = x.dim()
        shape = list(x.shape)
        r = self.repeat_interleave_repeats
        dim = self.sort_dim % ndim
        R = shape[dim]
        L = R * r
        D = _prod(shape[dim + 1:])
        B = _prod(shape[:dim])
        Dp = _next_pow2(D)

        perm = [(i + 1) % ndim if i < dim else i - 1 for i in range(ndim)]
        ps = [xflat.stride()[perm[j]] for j in range(ndim)]

        xrow = torch.empty((B, R, D), device=dev, dtype=x.dtype)
        _gather_kernel[(B * R * D,)](xflat, xrow, ps[0], ps[1], ps[2], ps[3], B, R, D)

        # repeat_interleave along R: yrow[b, rr*r+rr2, dd] = xrow[b, rr, dd]
        yrow = xrow.reshape(B, R, 1, D).expand(B, R, r, D).reshape(B, L, D).contiguous()
        if L > 1:
            _sort_rows_kernel[(B * D,)](yrow, B, L, D)

        out_shape = list(shape)
        out_shape[dim] = L
        out = torch.empty(out_shape, device=dev, dtype=x.dtype)
        dstr = list(out.stride())
        dperm = [dstr[perm[j]] for j in range(ndim)]
        _unpermute_kernel[(B * L * D,)](yrow, out, dperm[0], dperm[1], dperm[2], dperm[3], B, L, D)
        return out
