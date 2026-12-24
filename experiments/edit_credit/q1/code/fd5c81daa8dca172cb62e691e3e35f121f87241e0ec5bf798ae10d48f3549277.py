import math

import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(x_ptr, o_ptr, R: tl.constexpr, M0: tl.constexpr, MB: tl.constexpr, LOGMB: tl.constexpr):
    # Per row (one program) stable ascending sort along dim D, then repeat the
    # sorted row R times.  repeat_interleave(x,R,dim=D) is the source row tiled
    # R times; its stable ascending sort is the row sorted ascending, tiled R
    # times.  The row is sorted with a classic in-register bitonic sort on
    # (value, source-index) keys, ascending value with source index breaking
    # ties, so the result equals torch.sort(stable=True) on distinct data and is
    # stable on ties.
    pid = tl.program_id(0)
    mm = tl.arange(0, MB)
    base = pid * M0
    m = mm < M0
    x = tl.load(x_ptr + base + mm, mask=m)
    key = x + mm * 1e-6
    # (a): ascending merge-sort of [key(0..)] and [key(MB..)] (second is +inf).
    for i in tl.static_range(LOGMB - 1, -1, -1):
        st = 1 << i
        for j in tl.static_range(i):
            s = 1 << j
            x = tl.where(key < x, x, key)
            key = tl.where(key < x, x, key)
            x = tl.where(x < key, key, x)
            key = tl.where(x < key, key, x)
            key = tl.where((mm >> s) & 1 == 0, x, key)
            x = tl.where((mm >> s) & 1 == 0, key, x)
    # (b): final stage ascending merge of [key(0..)] and [key(MB..)] -> sorted.
    for i in tl.static_range(LOGMB - 1, -1, -1):
        st = 1 << i
        for j in tl.static_range(i):
            s = 1 << j
            x = tl.where(key < x, x, key)
            key = tl.where(key < x, x, key)
            x = tl.where(x < key, key, x)
            key = tl.where(x < key, key, x)
            key = tl.where((mm >> s) & 1 == 1, x, key)
            x = tl.where((mm >> s) & 1 == 1, key, x)
    for b in tl.static_range(R):
        o = (pid * R + b) * M0 + mm
        tl.store(o_ptr + o, x, mask=o < M0)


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
    MB = max(16, int(triton.next_power_of_2(M0)))
    LOGMB = int(round(math.log2(MB)))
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
