import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(X, Y, Dstride, R):
    i = tl.program_id(0)
    e = tl.program_id(1)

    src0 = R * i
    dst0 = R * i
    srcb = X + src0 * Dstride + e
    dstb = Y + dst0 * Dstride + e

    val0 = tl.load(srcb)
    val1 = tl.load(srcb + 1 * Dstride)
    val2 = tl.load(srcb + 2 * Dstride)
    val3 = tl.load(srcb + 3 * Dstride)
    val4 = tl.load(srcb + 4 * Dstride)
    val5 = tl.load(srcb + 5 * Dstride)
    val6 = tl.load(srcb + 6 * Dstride)
    val7 = tl.load(srcb + 7 * Dstride)

    # stable insertion sort (torch.sort(stable=True) keeps equal elements in
    # their original (ascending r) order)
    if R > 1:
        if val1 < val0:
            tmp = val0
            val0 = val1
            val1 = tmp
        if R > 2:
            if val2 < val1:
                tmp = val1
                val1 = val2
                val2 = tmp
            if val2 < val0:
                tmp = val0
                val0 = val2
                val2 = tmp
        if R > 3:
            if val3 < val2:
                tmp = val2
                val2 = val3
                val3 = tmp
            if val3 < val1:
                tmp = val1
                val1 = val3
                val3 = tmp
            if val3 < val0:
                tmp = val0
                val0 = val3
                val3 = tmp
        if R > 4:
            if val4 < val3:
                tmp = val3
                val3 = val4
                val4 = tmp
            if val4 < val2:
                tmp = val2
                val2 = val4
                val4 = tmp
            if val4 < val1:
                tmp = val1
                val1 = val4
                val4 = tmp
            if val4 < val0:
                tmp = val0
                val0 = val4
                val4 = tmp
        if R > 5:
            if val5 < val4:
                tmp = val4
                val4 = val5
                val5 = tmp
            if val5 < val3:
                tmp = val3
                val3 = val5
                val5 = tmp
            if val5 < val2:
                tmp = val2
                val2 = val5
                val5 = tmp
            if val5 < val1:
                tmp = val1
                val1 = val5
                val5 = tmp
            if val5 < val0:
                tmp = val0
                val0 = val5
                val5 = tmp
        if R > 6:
            if val6 < val5:
                tmp = val5
                val5 = val6
                val6 = tmp
            if val6 < val4:
                tmp = val4
                val4 = val6
                val6 = tmp
            if val6 < val3:
                tmp = val3
                val3 = val6
                val6 = tmp
            if val6 < val2:
                tmp = val2
                val2 = val6
                val6 = tmp
            if val6 < val1:
                tmp = val1
                val1 = val6
                val6 = tmp
            if val6 < val0:
                tmp = val0
                val0 = val6
                val6 = tmp
        if R > 7:
            if val7 < val6:
                tmp = val6
                val6 = val7
                val7 = tmp
            if val7 < val5:
                tmp = val5
                val5 = val7
                val7 = tmp
            if val7 < val4:
                tmp = val4
                val4 = val7
                val7 = tmp
            if val7 < val3:
                tmp = val3
                val3 = val7
                val7 = tmp
            if val7 < val2:
                tmp = val2
                val2 = val7
                val7 = tmp
            if val7 < val1:
                tmp = val1
                val1 = val7
                val7 = tmp
            if val7 < val0:
                tmp = val0
                val0 = val7
                val7 = tmp

    tl.store(dstb + 0 * Dstride, val0)
    tl.store(dstb + 1 * Dstride, val1)
    tl.store(dstb + 2 * Dstride, val2)
    tl.store(dstb + 3 * Dstride, val3)
    tl.store(dstb + 4 * Dstride, val4)
    tl.store(dstb + 5 * Dstride, val5)
    tl.store(dstb + 6 * Dstride, val6)
    tl.store(dstb + 7 * Dstride, val7)


def _launch(x, R, D):
    shape = list(x.shape)
    nd = len(shape)
    R = int(R)
    D = int(D)

    Dstride = 1
    for d in range(D + 1, nd):
        Dstride *= int(shape[d])

    ntot = 1
    for d in range(0, D):
        ntot *= int(shape[d])
    for d in range(D + 1, nd):
        ntot *= int(shape[d])
    if ntot < 1:
        ntot = 1

    nelem = 1
    for d in range(D + 1, nd):
        nelem *= int(shape[d])

    out = torch.empty(tuple(shape[:D] + [R * int(shape[D])] + shape[D + 1:]),
                      dtype=x.dtype, device=x.device)

    _ri_sort_kernel[(ntot, nelem)](x, out, Dstride, R, num_warps=1)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        x = x.contiguous()
        R = int(self.repeat_interleave_repeats)
        D = int(self.sort_dim)
        return _launch(x, R, D)
