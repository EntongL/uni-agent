import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, N, scalar, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = x + scalar

    # parallel bitonic sort over the block (padded tail with large finite sentinel stays at end)
    INF = 1e30
    neg_inf = tl.where(mask, x, INF)
    for k in tl.static_range(1, BLOCK_SIZE):
        for j in tl.static_range(k, 0, -1):
            jj = k - j
            pair = (offs >> jj) & 1
            swap = (pair == 0) & (j > 1)
            partner = offs ^ (1 << jj)
            pmask = partner < N
            pv = tl.load(X + partner, mask=pmask, other=INF) + scalar
            pv = tl.where(pmask, pv, INF)
            mn = tl.minimum(neg_inf, pv)
            mx = tl.maximum(neg_inf, pv)
            neg_inf = tl.where(swap, mn, mx)

    out = tl.where(mask, neg_inf, 0.0)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        if n == 0:
            return x.clone()
        BLOCK_SIZE = max(16, triton.next_power_of_2(n))
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        out = torch.empty_like(x)
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _add_sort_kernel[grid](x, out, n, self.scalar, BLOCK_SIZE=BLOCK_SIZE)
        return out
