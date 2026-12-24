import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(
    x_ptr, out_ptr,
    K, R, n_inner,
    Kp,
    S1, S2, S3, S4, S5,
    O1, O2, O3, O4, O5,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    kk = pid * K + k // R
    k_mask = k < Kp

    # canonical source element for repeat_interleave slot k: kk = pid*K + k//R
    if NDIM == 1:
        addr = kk * S1
    elif NDIM == 2:
        a = kk // n_inner
        b = kk - a * n_inner
        addr = a * S1 + b * S2
    elif NDIM == 3:
        a = kk // n_inner
        rem = kk - a * n_inner
        b = rem // (K // R)
        c = rem - b * (K // R)
        addr = a * S1 + b * S2 + c * S3
    elif NDIM == 4:
        a = kk // n_inner
        rem = kk - a * n_inner
        b = rem // (K // R)
        rem2 = rem - b * (K // R)
        c = rem2 // (K // (R * R))
        dd = rem2 - c * (K // (R * R))
        addr = a * S1 + b * S2 + c * S3 + dd * S4
    else:  # NDIM == 5 (exact canonical 5-level decomposition)
        a = kk // n_inner
        rem = kk - a * n_inner
        b = rem // (K // R)
        rem2 = rem - b * (K // R)
        c = rem2 // (K // (R * R))
        rem3 = rem2 - c * (K // (R * R))
        dd = rem3 // (K // (R * R * R))
        e = rem3 - dd * (K // (R * R * R))
        addr = a * S1 + b * S2 + c * S3 + dd * S4 + e * S5

    v = tl.load(x_ptr + addr, mask=k_mask)

    # canonical destination address for the repeat_interleave line slot k
    if NDIM == 1:
        oaddr = pid * Kp + k
    elif NDIM == 2:
        a2 = kk // n_inner
        b2 = kk - a2 * n_inner
        oaddr = a2 * O1 + b2 * O2
    elif NDIM == 3:
        a2 = kk // n_inner
        rem = kk - a2 * n_inner
        b2 = rem // (K // R)
        c2 = rem - b2 * (K // R)
        oaddr = a2 * O1 + b2 * O2 + c2 * O3
    elif NDIM == 4:
        a2 = kk // n_inner
        rem = kk - a2 * n_inner
        b2 = rem // (K // R)
        rem2 = rem - b2 * (K // R)
        c2 = rem2 // (K // (R * R))
        dd2 = rem2 - c2 * (K // (R * R))
        oaddr = a2 * O1 + b2 * O2 + c2 * O3 + dd2 * O4
    else:  # NDIM == 5 (exact canonical 5-level decomposition)
        a2 = kk // n_inner
        rem = kk - a2 * n_inner
        b2 = rem // (K // R)
        rem2 = rem - b2 * (K // R)
        c2 = rem2 // (K // (R * R))
        rem3 = rem2 - c2 * (K // (R * R))
        dd2 = rem3 // (K // (R * R * R))
        e2 = rem3 - dd2 * (K // (R * R * R))
        oaddr = a2 * O1 + b2 * O2 + c2 * O3 + dd2 * O4 + e2 * O5

    tl.store(out_ptr + oaddr, v, mask=k_mask)

    # stable ascending sort of the (Kp,) line via in-register per-offset shifts
    cr = tl.load(out_ptr + oaddr, mask=k_mask)
    for s in tl.static_range(1, BLOCK):
        m = ((k + s) < BLOCK) & k_mask
        gt = tl.where(m, tl.load(out_ptr + oaddr - s, mask=m) > cr, False)
        cr = tl.where(gt, tl.load(out_ptr + oaddr - s, mask=m), cr)
    tl.store(out_ptr + oaddr, cr, mask=k_mask)


def _next_pow2(v):
    n = 1
    while n < v:
        n *= 2
    return n


def _is_pow2(v):
    return v > 0 and (v & (v - 1)) == 0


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

        if not (ndim <= 5 and Kp <= 65535 and _is_pow2(Kp)):
            return torch.sort(
                torch.repeat_interleave(x, R, dim=d), dim=d, stable=self.sort_stable
            )[0]

        perm = [d] + [i for i in range(ndim) if i != d]
        x_can_shape = [K] + [shape[i] for i in perm[1:]]
        while len(x_can_shape) < 6:
            x_can_shape.append(1)
        x_can_shape = x_can_shape[:6]
        x_can = x.permute(perm).reshape(x_can_shape)
        xs = x_can.stride()

        sizes = [Kp] + [shape[i] for i in perm[1:]]
        while len(sizes) < 6:
            sizes.append(1)
        sizes = sizes[:6]
        out = torch.empty(sizes, device=dev, dtype=x.dtype)
        os_ = out.stride()

        n_inner = 1
        for t in x_can_shape[1:]:
            n_inner = n_inner * t

        _ri_sort_kernel[(x_can_shape[0],)](
            x_can, out,
            K, R, n_inner, Kp,
            xs[1], xs[2], xs[3], xs[4], xs[5],
            os_[1], os_[2], os_[3], os_[4], os_[5],
            NDIM=ndim,
            BLOCK=_next_pow2(Kp),
        )

        return out.reshape([Kp if i == 0 else shape[perm[i]] for i in range(ndim)]).contiguous()
