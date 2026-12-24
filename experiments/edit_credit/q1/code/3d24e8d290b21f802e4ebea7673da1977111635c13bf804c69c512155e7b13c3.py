import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(
    x_can_ptr,
    out_ptr,
    B,
    XS0, XS1, XS2, XS3,
    O0, O1, O2, O3,
    NDIM: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    Kp: tl.constexpr,
    ASCENDING: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)

    # ---- build the contiguous x_can index (parallel gather, all host-known strides) ----
    # kk = offs // R ; kr = kk // K
    kk = offs // R
    kr = kk // K
    k1 = kk % K
    k2 = kr % K
    k3 = kr // K
    # ---- build the contiguous out index (same kk,kr,k1,k2,k3 -> same linear element) ----
    b = pid
    so = offs % K
    o1 = so % K
    o2 = (so // K) % K
    o3 = so // (K * K)

    xi = (b * XS0 + k1 * XS1 + k2 * XS2 + k3 * XS3)
    if NDIM == 2:
        xi = (k1 * XS1 + k2 * XS2)
    if NDIM == 3:
        xi = (k1 * XS1 + k2 * XS2 + k3 * XS3)

    vi = (b * O0 + o1 * O1 + o2 * O2 + o3 * O3)
    if NDIM == 2:
        vi = (o1 * O1 + o2 * O2)
    if NDIM == 3:
        vi = (o1 * O1 + o2 * O2 + o3 * O3)

    val = tl.load(x_can_ptr + xi)
    val = tl.sort(val, 0, descending=(not ASCENDING))
    tl.store(out_ptr + vi, val)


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

        # permute sort dim to the FRONT -> canonical x_can, contiguous strides
        perm = [d] + [i for i in range(ndim) if i != d]
        x_can = x.permute(perm).contiguous()
        xs = list(x_can.stride())

        sizes = [Kp] + [shape[i] for i in perm[1:]]
        out = torch.empty(sizes, device=dev, dtype=x.dtype)
        os_ = list(out.stride())

        # pad stride lists to 4 entries with zeros (unused dims contribute 0)
        xs4 = xs + [0] * (4 - len(xs))
        os4 = os_ + [0] * (4 - len(os_))

        BLOCK = _next_pow2(Kp)
        B = out.numel() // Kp
        _ri_sort_kernel[(B,)](
            x_can, out,
            B,
            xs4[0], xs4[1], xs4[2], xs4[3],
            os4[0], os4[1], os4[2], os4[3],
            NDIM=ndim,
            K=K,
            R=R,
            Kp=Kp,
            ASCENDING=True,
            BLOCK=BLOCK,
        )

        return out.reshape([Kp if i == 0 else shape[perm[i]] for i in range(ndim)])
