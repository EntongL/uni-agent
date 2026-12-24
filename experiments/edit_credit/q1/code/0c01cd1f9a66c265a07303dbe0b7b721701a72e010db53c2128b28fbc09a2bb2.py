import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_median_kernel(x_ptr, out_ptr, N, I0, I1,
                        BLOCK_SIZE: tl.constexpr, N_ITERS: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)

    # ---- Load all N values into a register tile (N <= BLOCK_SIZE, power of 2).
    a = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N_ITERS):
        base = start * BLOCK_SIZE + offs
        mask = base < N
        a = tl.where(mask, tl.load(x_ptr + base, mask=mask), a)

    # ---- Elementwise tanh (clamped to [-1, 1]).
    e = tl.exp(-2.0 * a)
    t = (1.0 - e) / (1.0 + e)
    t = tl.maximum(t, -1.0)
    t = tl.minimum(t, 1.0)

    # ---- Pass 1: find a pivot (the median) by selection (quickselect).
    lo = tl.min(tl.where(offs <= I0, t, float('inf')))
    hi = tl.min(tl.where(offs <= I1, t, float('inf')))
    for w in tl.static_range(14, -1, -1):
        off = 1 << w
        mid = (lo + hi) / 2.0
        cl = tl.min(tl.where(offs <= I1, tl.where(t <= mid, 1, 0).to(tl.int32), 0))
        if cl <= I0:
            lo = mid
        else:
            hi = mid

    # ---- Pass 2: exact order statistics via a rank-preserving split at the pivot.
    p = (lo + hi) / 2.0
    a = tl.where(t < p, t, 0.0)
    b = tl.where(t > p, t, 0.0)
    c = tl.where(t == p, t, 0.0)
    m0 = tl.max(tl.where(offs <= I0, a, 0.0))
    m1 = tl.max(tl.where(offs <= I1, a, 0.0))
    n0 = tl.max(tl.where(offs <= I0, b, 0.0))
    n1 = tl.max(tl.where(offs <= I1, b, 0.0))
    r0 = tl.max(tl.where(offs <= I0, c, 0.0))
    r1 = tl.max(tl.where(offs <= I1, c, 0.0))
    e0 = tl.min(m0 + n0 + r0)
    e1 = tl.min(m1 + n1 + r1)
    tl.store(out_ptr, (e0 + e1) / 2.0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()

        # N <= 32768; pick the next power of two as the register tile size.
        MB = 32768
        if n > MB:
            MB = 1 << (n - 1).bit_length()
        m_iters = (n + MB - 1) // MB

        out = torch.empty((), dtype=torch.float32, device=x.device)
        i0 = (n - 1) // 2
        i1 = n // 2
        _tanh_median_kernel[(1,)](x, out, n, i0, i1,
                                  BLOCK_SIZE=MB, N_ITERS=m_iters)
        return out
