import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, N, scalar, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # single load of the whole tensor, add scalar, pad tail with large finite sentinel
    v = tl.load(X + offs, mask=mask, other=1e30) + scalar

    # odd-even transposition sort (parallel merge-exchange), register-resident
    for it in range(BLOCK_SIZE):
        phase = it % 2
        pv = tl.load(X + (offs ^ 1), mask=(offs ^ 1) < N, other=1e30) + scalar
        mn = tl.minimum(v, pv)
        mx = tl.maximum(v, pv)
        swap = (offs % 2) == phase
        v = tl.where(swap, mn, mx)

    out = tl.where(mask, v, 0.0)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.size(), dtype=x.dtype, device=x.device).reshape(-1)
        BLOCK_SIZE = triton.next_power_of_2(x.numel())
        _add_sort_kernel[(1,)](x, out, x.numel(), self.scalar, BLOCK_SIZE=BLOCK_SIZE)
        return out
