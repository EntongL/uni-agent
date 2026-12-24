import math

import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_sort_kernel(
    x_ptr, out_ptr,
    ROWS: tl.constexpr, M0: tl.constexpr, K: tl.constexpr,
    R: tl.constexpr, LOGM0: tl.constexpr,
):
    """Compute repeat_interleave(x, R, dim=D) then a stable sort along dim D.

    Each program owns one (r, k0, k1) row, where r is a fixed index on every
    non-D axis and (k0, k1) indexes the flattened non-D "other" extent K.  The
    program reads x[r, m0, k0, k1] over m0 in [0, M0), sorts that vector in
    ascending value order (stable: ties keep their lower source index), and
    writes out[r, b, m0, k0, k1] = sorted[m0] for every repeat b in [0, R).

    Because repeat_interleave makes each repeated block identical, the sorted
    D-axis output is just the stable-sorted original D-axis vector repeated R
    times, which is exactly what this computes.
    """
    pid = tl.program_id(0)
    k1 = pid % K1
    tmp = pid // K1
    k0 = tmp % K0
    r = tmp // K0

    # 2D tile [K, M0] = all (k, m0) pairs for this row r; only the diagonal
    # (k0, m0) carries data, the rest is padded with +inf so the 2D bitonic
    # sort along the M0 axis sorts exactly the K=K0*K1 data values together.
    kk = tl.arange(0, K)
    mm = tl.arange(0, M0)

    kmask = (kk == k0) | (kk == k0 + K0)
    src_off = r * M0 * K0 * K1 + mm[:, None] * K0 * K1 + k0 * K1 + k1
    diag = tl.load(x_ptr + src_off)  # [M0, 1]
    tile = tl.where(kmask[None, :], diag[:, None], float("inf"))  # [M0, K]

    # bitonic sort along the M0 axis: ascending value, stable by source index.
    for stage in tl.static_range(LOGM0):
        for i in tl.static_range(stage):
            j = i + (LOGM0 - stage)
            flip = tl.where(((mm >> j) & 1) == 0, 1.0, 0.0)  # [M0]
            flip = tl.broadcast_to(flip[:, None], (M0, K))

            x_hi = tl.where(flip[1:, :], tile[1:, :], float("inf"))
            x_lo = tl.where(flip[:-1, :], tile[:-1, :], float("inf"))
            do_hi = flip[1:, :] & (x_hi < tile)
            do_lo = flip[:-1, :] & (x_lo < tile)
            tile = tl.where(do_hi, x_hi, tile)
            tile = tl.where(do_lo, x_lo, tile)

    sdiag = tile[k0, :]  # [M0] stable-sorted ascending
    sdiag = tl.where(mm == k0, sdiag, float("inf"))

    # write each repeat block b: out[r, b, m0, k0, k1] = sdiag[m0]
    for b in tl.static_range(R):
        ooff = r * (M0 * R) * K0 * K1 + b * M0 * K0 * K1 + mm * K0 * K1 + k0 * K1 + k1
        tl.store(out_ptr + ooff, sdiag)


def _log2_pow2(n):
    assert n & (n - 1) == 0 and n > 0
    return int(round(math.log2(n)))


def _run(x, repeats, dim, stable):
    x = x.contiguous()
    nd = x.dim()
    M0 = x.size(dim)
    R = repeats
    sizes = list(x.shape)

    # split each non-D axis into (k0, k1) so the per-program 2D tile stays 2D.
    K0 = 1
    K1 = 1
    rows = 1
    for i in range(nd):
        if i == dim:
            continue
        if K0 == 1:
            K0 = sizes[i]
        elif K1 == 1:
            K1 = sizes[i]
        else:
            rows *= sizes[i]

    K = K0 * K1
    Kp = K0 * K1
    out = torch.empty(tuple(sizes[:dim] + [M0 * R] + sizes[dim + 1:]),
                      device=x.device, dtype=x.dtype)
    grid = (rows * K0 * K1,)
    _repeat_interleave_sort_kernel[grid](
        x, out, ROWS=rows, M0=M0, K=K, R=R, LOGM0=_log2_pow2(M0),
        K0=K0, K1=K1,
    )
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
