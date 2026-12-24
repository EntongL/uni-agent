import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_median_kernel(x_ptr, out_ptr, N, I0, I1,
                        BLOCK_SIZE: tl.constexpr, N_ITERS: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    # Load all N values into a register tile (N <= BLOCK_SIZE, power of two).
    a = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N_ITERS):
        base = start * BLOCK_SIZE + offs
        mask = base < N
        a = tl.where(mask, tl.load(x_ptr + base, mask=mask), a)

    # Elementwise tanh (clamped to [-1, 1]) on the register tile.
    e = tl.exp(-2.0 * a)
    t = (1.0 - e) / (1.0 + e)
    t = tl.minimum(t, 1.0)
    t = tl.maximum(t, -1.0)

    # Find the (I0+1)-th and (I1+1)-th smallest values via pairwise min
    # reduction.  min keeps 'inf' for out-of-range lanes, so no inf-inf.
    m0 = tl.full((), float('inf'), dtype=tl.float32)
    m1 = tl.full((), float('inf'), dtype=tl.float32)
    for w in tl.static_range(15, -1, -1):
        off = 1 << w
        mask0 = (offs < off) & (offs <= I0)
        mask1 = (offs < off) & (offs <= I1)
        a0 = tl.where(mask0, t, float('inf'))
        a1 = tl.where(mask1, t, float('inf'))
        b0 = tl.where((offs >= off) & (offs < (2 * off)) & (offs <= I0), t, float('inf'))
        b1 = tl.where((offs >= off) & (offs < (2 * off)) & (offs <= I1), t, float('inf'))
        m0 = tl.minimum(m0, tl.minimum(a0, b0))
        m1 = tl.minimum(m1, tl.minimum(a1, b1))

    tl.store(out_ptr, (m0 + m1) / 2.0)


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
