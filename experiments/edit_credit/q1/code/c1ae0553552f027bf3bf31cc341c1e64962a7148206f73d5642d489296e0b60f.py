import torch
import triton
import triton.language as tl

_SENTINEL = 3.4e38


@triton.jit
def _add_sort_kernel(X, Y, scalar, N, BLOCK_SIZE: tl.constexpr, SENTINEL: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    v = tl.load(X + offs, mask=mask, other=SENTINEL)
    v = v + scalar
    idx = tl.arange(0, BLOCK_SIZE)

    # Selection sort ascending. Fully static nested loop over the block;
    # out-of-range lanes are masked to a large finite sentinel so they never
    # win and never produce NaN.
    for i in tl.static_range(0, BLOCK_SIZE):
        jmask = (idx > i) & (idx < N)
        jv = tl.where(jmask, v, SENTINEL)
        m = tl.min(jv)
        # argmin: first j with jv == m (deterministic, no NaN)
        argmin = tl.sum(tl.where((jv == m) & jmask, 1, 0))
        eqi = (idx == i)
        eqj = (idx == argmin)
        vi = tl.sum(tl.where(eqi, v, 0.0))
        vj = tl.sum(tl.where(eqj, v, 0.0))
        v = tl.where(eqi, vj, v)
        v = tl.where(eqj, vi, v)

    tl.store(Y + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 64
        if N < BLOCK_SIZE:
            BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _add_sort_kernel[grid](x, out, self.scalar, N, BLOCK_SIZE=BLOCK_SIZE, SENTINEL=_SENTINEL)
        return out
