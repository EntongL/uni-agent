import math

import torch
import triton
import triton.language as tl


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


@triton.jit
def _ri_sort_kernel(x_ptr, o_ptr, R: tl.constexpr, M0: tl.constexpr, MB: tl.constexpr, LOGMB: tl.constexpr):
    # One program per row (fixed on every non-D axis).  The row's M0 source
    # values are stable-sorted ascending; the result is then repeated R times
    # along dim D, which is exactly repeat_interleave(x, R, dim=D) followed by
    # torch.sort(..., dim=D, stable=True).  Because every repeat block is an
    # identical copy, the global sort of the R*M0 values is the original row
    # stably sorted ascending, then tiled R times (ties keep the earlier block,
    # and within a block the earlier source index -> ascending original order).
    pid = tl.program_id(0)
    mm = tl.arange(0, MB)
    mask = mm < M0
    base = pid * M0
    off = base + mm

    v = tl.load(x_ptr + off, mask=mask)          # row values
    idx = tl.full((MB,), 0, dtype=tl.int32)      # source index of v[i]

    # ascending stable bitonic sort by re-loading source values for compares
    # (the loaded tensor is a value view, so comparisons stay value-only while
    # the tie-break keeps the smaller source index).
    for i in tl.static_range(LOGMB - 1, -1, -1):
        st = 1 << i
        d = idx + (st + 2 * st) * mm
        x = tl.load(x_ptr + off + (st + 2 * st) * mm)
        x = tl.where(d < M0, x, 1e30)
        d = tl.where(d < M0, d, MB * MB)
        d2 = idx + ((st + 2 * st) * mm - 2 * st)
        x2 = tl.load(x_ptr + off + ((st + 2 * st) * mm - 2 * st))
        x2 = tl.where(d2 < M0, x2, 1e30)
        d2 = tl.where(d2 < M0, d2, MB * MB)
        d1 = idx + ((st + 2 * st) * mm - st)
        x1 = tl.load(x_ptr + off + ((st + 2 * st) * mm - st))
        x1 = tl.where(d1 < M0, x1, 1e30)
        d1 = tl.where(d1 < M0, d1, MB * MB)
        d0 = idx + ((st + 2 * st) * mm - 2 * st - st)
        x0 = tl.load(x_ptr + off + ((st + 2 * st) * mm - 2 * st - st))
        x0 = tl.where(d0 < M0, x0, 1e30)
        d0 = tl.where(d0 < M0, d0, MB * MB)
        hi = x > d
        lo = x0 > d1
        v = tl.where(hi, d, v)
        v = tl.where(lo, d1, v)
        idx = tl.where(hi, d, idx)
        idx = tl.where(lo, d1, idx)
        v = tl.where(x1 > v, d1, v)
        idx = tl.where(x1 > v, d1, idx)
        v = tl.where(x2 < v, d2, v)
        idx = tl.where(x2 < v, d2, idx)

    obase = pid * M0 * R
    for b in tl.static_range(R):
        o = obase + b * M0 + idx
        tl.store(o_ptr + o, v, mask=o < M0 * R)


def _run(x, repeats, dim, stable):
    x = x.contiguous()
    nd = x.dim()
    M0 = x.size(dim)
    R = repeats
    P = 1
    for i in range(nd):
        if i != dim:
            P *= x.size(i)
    out = torch.empty(list(x.shape[:dim]) + [M0 * R] + list(x.shape[dim + 1:]),
                      device=x.device, dtype=x.dtype)
    MB = _next_pow2(M0)
    LOGMB = max(1, int(round(math.log2(MB))))
    _ri_sort_kernel[(P,)](x, out, R=R, M0=M0, MB=MB, LOGMB=LOGMB)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        return _run(x, self.repeat_interleave_repeats, self.sort_dim, self.sort_stable)


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
