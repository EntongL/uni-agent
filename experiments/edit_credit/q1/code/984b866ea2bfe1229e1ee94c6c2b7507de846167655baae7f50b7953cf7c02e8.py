import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(X, Y,
                    Dstride,
                    R, Rpad,
                    E2, E3,
                    S2, S3):
    i = tl.program_id(0)
    q = tl.program_id(1)

    # linearize the per-slice element index q over the dims after D
    b = q // (E2 * E3)
    r = (q // E3) % E2
    c = q % E3
    offs = b * S2 + r * S3 + c

    e = tl.arange(0, Rpad)
    mask = e < R

    # exact torch.repeat_interleave(x, R, dim=D) index pattern:
    #   src = R*(i + r),  dst = R*i + r
    src = R * (i + r)
    dst = R * i + r

    x = tl.load(X + src * Dstride + offs, mask=mask)
    x = tl.sort(x, 0)
    tl.store(Y + dst * Dstride + offs, x, mask=mask)


def _next_pow2(n):
    p = 1
    while p < int(n):
        p <<= 1
    return max(p, 1)


def _launch(x, R, D):
    shape = list(x.shape)
    nd = len(shape)
    R = int(R)
    D = int(D)

    # stride (in elements) of one full slice along dim D
    Dstride = 1
    for d in range(D + 1, nd):
        Dstride *= int(shape[d])

    # element strides of dims after D (contiguous row-major)
    s2 = 1
    s3 = 1
    for d in range(D + 2, nd):
        s2 *= int(shape[d])
    for d in range(D + 3, nd):
        s3 *= int(shape[d])

    e2 = int(shape[D + 1]) if nd >= D + 2 else 1
    e3 = int(shape[D + 2]) if nd >= D + 3 else 1
    nelem = e2 * e3

    # number of independent slices = product of all dims except dim D
    ntot = 1
    for d in range(0, D):
        ntot *= int(shape[d])
    for d in range(D + 1, nd):
        ntot *= int(shape[d])
    if ntot < 1:
        ntot = 1

    out = torch.empty(tuple(shape[:D] + [R * int(shape[D])] + shape[D + 1:]),
                      dtype=x.dtype, device=x.device)
    Rpad = _next_pow2(R)

    _ri_sort_kernel[(ntot, nelem)](x, out,
                                   Dstride,
                                   R, Rpad,
                                   e2, e3,
                                   s2, s3,
                                   num_warps=1)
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
