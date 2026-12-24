import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(
    x_can_ptr,
    out_ptr,
    X0, X1, X2, X3, X4, X5,
    O0, O1, O2, O3, O4, O5,
    NDIM: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    Kp: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    a0 = pid
    rem = pid
    if NDIM >= 2:
        a1 = rem % X1
        rem = rem // X1
    if NDIM >= 3:
        a2 = rem % X2
        rem = rem // X2
    if NDIM >= 4:
        a3 = rem % X3
        rem = rem // X3
    if NDIM >= 5:
        a4 = rem % X4
        rem = rem // X4
    if NDIM >= 6:
        a5 = rem % X5

    s = tl.arange(0, BLOCK)
    m = s < Kp
    kk = s // R
    k1 = kk % K
    kr = kk // K
    if NDIM >= 2:
        k2 = kr % K
        kr = kr // K
    if NDIM >= 3:
        k3 = kr % K
        kr = kr // K
    if NDIM >= 4:
        k4 = kr % K
        kr = kr // K
    if NDIM >= 5:
        k5 = kr % K
        kr = kr // K
    if NDIM >= 6:
        k6 = kr % K

    xo = a0 * X0 + k1 * X1
    oo = a0 * O0 + k1 * O1
    if NDIM >= 2:
        xo += k2 * X2
        oo += k2 * O2
    if NDIM >= 3:
        xo += k3 * X3
        oo += k3 * O3
    if NDIM >= 4:
        xo += k4 * X4
        oo += k4 * O4
    if NDIM >= 5:
        xo += k5 * X5
        oo += k5 * O5
    if NDIM >= 6:
        xo += k6 * X5
        oo += k6 * O5

    v = tl.load(x_can_ptr + xo, mask=m)

    # ---- ascending bitonic sort of the (Kp,) line, fully in register ----
    L: tl.constexpr = _log2(BLOCK)
    INF = float("inf")
    for k in tl.static_range(1, L + 1):
        for j in tl.static_range(L - k, 0, -1):
            jj = (1 << j)
            for i in tl.static_range(jj, 0, -2):
                ii = (1 << i)
                lo = s & (ii - 1)
                hi = lo + ii
                is_hi = (s & ii) != 0
                sp = tl.where(is_hi, lo, hi)
                w = tl.load(out_ptr + oo + sp, mask=m)
                dir_asc = is_hi ^ ((s % (2 * ii)) < ii)
                vv = tl.where(m, v, INF)
                ww = tl.where(m, w, INF)
                lo_val = tl.where(dir_asc, tl.min(vv, ww), tl.max(vv, ww))
                hi_val = tl.where(dir_asc, tl.max(vv, ww), tl.min(vv, ww))
                v = tl.where(m, lo_val, v)
                w = tl.where(m, hi_val, w)
                tl.store(out_ptr + oo + s, v, mask=m)
                tl.store(out_ptr + oo + sp, w, mask=m)
    tl.store(out_ptr + oo + s, v, mask=m)


def _next_pow2(v):
    n = 1
    while n < v:
        n *= 2
    return n


def _log2(v):
    e = 0
    while (1 << e) < v:
        e += 1
    return e


def _pad6(t, nd):
    t = list(t)
    while len(t) < 6:
        t.append(0)
    return t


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
        xs = _pad6(x_can.stride(), ndim)

        sizes = [Kp] + [shape[i] for i in perm[1:]]
        out = torch.empty(sizes, device=dev, dtype=x.dtype)
        os_ = _pad6(out.stride(), ndim)

        BLOCK = _next_pow2(Kp)
        _ri_sort_kernel[(out.numel() // Kp,)](
            x_can, out,
            xs[0], xs[1], xs[2], xs[3], xs[4], xs[5],
            os_[0], os_[1], os_[2], os_[3], os_[4], os_[5],
            NDIM=ndim,
            K=K,
            R=R,
            Kp=Kp,
            BLOCK=BLOCK,
        )

        return out.reshape([Kp if i == 0 else shape[perm[i]] for i in range(ndim)])
