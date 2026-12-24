import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(
    x_can_ptr,
    out_ptr,
    S1, S2, S3, S4, S5,
    O1, O2, O3, O4, O5,
    NDIM: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    N1: tl.constexpr, N2: tl.constexpr, N3: tl.constexpr, N4: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if NDIM == 1:
        a1 = 0
        a2 = 0
        a3 = 0
        a4 = 0
    elif NDIM == 2:
        a1 = pid % N1
        a2 = 0
        a3 = 0
        a4 = 0
    elif NDIM == 3:
        t = pid % (N1 * N2)
        a1 = t % N1
        a2 = (t // N1) % N2
        a3 = 0
        a4 = 0
    elif NDIM == 4:
        t = pid % (N1 * N2 * N3)
        a1 = t % N1
        a2 = (t // N1) % N2
        a3 = (t // (N1 * N2)) % N3
        a4 = 0
    else:  # NDIM == 5
        t = pid % (N1 * N2 * N3 * N4)
        a1 = t % N1
        a2 = (t // N1) % N2
        a3 = (t // (N1 * N2)) % N3
        a4 = (t // (N1 * N2 * N3)) % N4

    base = a1 * S1 + a2 * S2 + a3 * S3 + a4 * S4
    obase = a1 * O1 + a2 * O2 + a3 * O3 + a4 * O4

    # canonical repeat_interleave read: slot s -> element floor(s / R)
    s = tl.arange(0, BLOCK)
    m = s < K * R
    kk = s // R
    if NDIM == 1:
        off = base + kk * S5
    elif NDIM == 2:
        off = base + kk * S4
    elif NDIM == 3:
        off = base + kk * S3
    elif NDIM == 4:
        off = base + kk * S2
    else:
        off = base + kk * S1
    v = tl.load(x_can_ptr + off, mask=m)

    # ---- canonical repeat_interleave line + ascending bitonic sort, in register ----
    P: tl.constexpr = BLOCK
    INF = float("inf")
    for k in tl.static_range(1, tl.log2(P)):
        for j in tl.static_range(tl.log2(P) - k, 0, -1):
            jj = (1 << j)
            if jj > P:
                continue
            for i in tl.static_range(jj, 0, -2):
                ii = (1 << i)
                if ii > P:
                    continue
                lo = s & (ii - 1)
                hi = lo + ii
                is_hi = (s & ii) != 0
                sp = tl.where(is_hi, lo, hi)
                w = tl.load(out_ptr + obase + sp, mask=m)
                dir_asc = is_hi ^ ((s % (2 * ii)) < ii)
                vv = tl.where(m, v, INF)
                ww = tl.where(m, w, INF)
                lo_val = tl.where(dir_asc, tl.min(vv, ww), tl.max(vv, ww))
                hi_val = tl.where(dir_asc, tl.max(vv, ww), tl.min(vv, ww))
                v = tl.where(m, lo_val, v)
                w = tl.where(m, hi_val, w)
                tl.store(out_ptr + obase + s, v, mask=m)
                tl.store(out_ptr + obase + sp, w, mask=m)
    tl.store(out_ptr + obase + s, v, mask=m)


def _next_pow2(v):
    n = 1
    while n < v:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = int(repeat_interleave_repeats)
        self.sort_dim = int(sort_dim)
        self.sort_stable = bool(sort_stable)

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_interleave_repeats
        d = self.sort_dim
        shape = list(x.shape)
        ndim = len(shape)
        K = shape[d]
        Kp = K * R
        dev = x.device

        perm = [d] + [i for i in range(ndim) if i != d]
        x_can = x.permute(perm)
        xs = x_can.stride()

        sizes = [Kp] + [shape[i] for i in perm[1:]]
        out = torch.empty(sizes, device=dev, dtype=x.dtype)
        os_ = out.stride()

        T = [shape[perm[i]] for i in range(ndim - 1, 0, -1)]
        while len(T) < 5:
            T.append(1)
        N1, N2, N3, N4, N5 = T[0], T[1], T[2], T[3], T[4]

        xs1, xs2, xs3, xs4, xs5 = xs[1], xs[2], xs[3], xs[4], xs[5]
        os1, os2, os3, os4, os5 = os_[1], os_[2], os_[3], os_[4], os_[5]

        n_lines = 1
        for s_ in sizes[1:]:
            n_lines *= s_

        BLOCK = _next_pow2(Kp)
        _ri_sort_kernel[(n_lines,)](
            x_can, out,
            xs1, xs2, xs3, xs4, xs5,
            os1, os2, os3, os4, os5,
            NDIM=ndim,
            K=K,
            R=R,
            N1=N1, N2=N2, N3=N3, N4=N4,
            BLOCK=BLOCK,
        )

        return out.reshape([Kp if i == 0 else shape[perm[i]] for i in range(ndim)])
