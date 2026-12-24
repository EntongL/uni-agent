import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(Xp, Outp,
                    d0, d1, d2, d3,
                    s0, s1, s2, s3,
                    R, D,
                    STABLE: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr,
                    PAD0: tl.constexpr, PAD1: tl.constexpr, PAD2: tl.constexpr, PAD3: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m0 = offs_m // (d1 * d2 * d3)
    m1 = (offs_m // (d2 * d3)) % d1
    m2 = (offs_m // d3) % d2
    m3 = offs_m % d3
    n0 = offs_n // (d1 * d2 * d3)
    n1 = (offs_n // (d2 * d3)) % d1
    n2 = (offs_n // d3) % d2
    n3 = offs_n % d3
    # per-group base linear offset for the m- and n-axes
    mbase = m0 * s0 + m1 * s1 + m2 * s2 + m3 * s3
    nbase = n0 * s0 + n1 * s1 + n2 * s2 + n3 * s3
    if D == 0:
        # pair (g*d0 + i, g*d0 + i + 1)
        for g in range(0, d0 // R):
            for i in range(0, R):
                m = mbase + (g * R + i) * s0
                n = nbase + (g * R + i + 1) * s0
                xm = tl.load(Xp + m)
                xn = tl.load(Xp + n)
                res = tl.where(xm <= xn, xm, xn) if STABLE else tl.where(xn <= xm, xn, xm)
                tl.store(Outp + m, res)
                tl.store(Outp + n, res)
    elif D == 1:
        for g in range(0, d1 // R):
            for i in range(0, R):
                m = mbase + (g * R + i) * s1
                n = mbase + (g * R + i + 1) * s1
                xm = tl.load(Xp + m)
                xn = tl.load(Xp + n)
                res = tl.where(xm <= xn, xm, xn) if STABLE else tl.where(xn <= xm, xn, xm)
                tl.store(Outp + m, res)
                tl.store(Outp + n, res)
    elif D == 2:
        for g in range(0, d2 // R):
            for i in range(0, R):
                m = mbase + (g * R + i) * s2
                n = mbase + (g * R + i + 1) * s2
                xm = tl.load(Xp + m)
                xn = tl.load(Xp + n)
                res = tl.where(xm <= xn, xm, xn) if STABLE else tl.where(xn <= xm, xn, xm)
                tl.store(Outp + m, res)
                tl.store(Outp + n, res)
    else:
        for g in range(0, d3 // R):
            for i in range(0, R):
                m = mbase + (g * R + i) * s3
                n = mbase + (g * R + i + 1) * s3
                xm = tl.load(Xp + m)
                xn = tl.load(Xp + n)
                res = tl.where(xm <= xn, xm, xn) if STABLE else tl.where(xn <= xm, xn, xm)
                tl.store(Outp + m, res)
                tl.store(Outp + n, res)


def _launch(x, R, D, stable):
    shape = list(x.shape)
    nd = len(shape)
    d = [1, 1, 1, 1]
    for k in range(nd):
        d[k] = shape[k]
    s = [1, 1, 1, 1]
    if nd == 1:
        s = [1, 1, 1, 1]
    elif nd == 2:
        s = [shape[1], 1, 1, 1]
    elif nd == 3:
        s = [shape[1] * shape[2], shape[2], 1, 1]
    else:
        s = [shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1]

    M = x.numel()
    BM = 16
    BN = 16
    grid = (triton.cdiv(M, BM), triton.cdiv(M, BN))
    _ri_sort_kernel[grid](
        x, x,
        d[0], d[1], d[2], d[3],
        s[0], s[1], s[2], s[3],
        R, D,
        STABLE=stable,
        BM=BM, BN=BN,
        PAD0=0, PAD1=0, PAD2=0, PAD3=0,
        num_warps=4,
    )
    return x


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
        return _launch(x, R, D, bool(self.sort_stable))
