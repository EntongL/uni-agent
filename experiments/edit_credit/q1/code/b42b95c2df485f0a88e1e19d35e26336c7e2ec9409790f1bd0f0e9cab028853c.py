import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, N, scalar, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    INF = 1e30
    # single load, add scalar, pad tail with large finite sentinel (sorts to end)
    cur = tl.load(X + offs, mask=mask, other=INF)
    cur = cur + scalar

    # bitonic sort (ascending); partner fetched from input each step, padded to sentinel
    for k in tl.static_range(1, BLOCK_SIZE):
        for j in tl.static_range(k, 0, -1):
            jj = k - j
            phase = (j >> k) & 1
            swap = (phase == 0) & (j > 1)
            partner = offs ^ (1 << jj)
            pmask = partner < N
            pv = tl.load(X + partner, mask=pmask, other=INF) + scalar
            mn = tl.minimum(cur, pv)
            mx = tl.maximum(cur, pv)
            cur = tl.where(swap, mn, mx)

    out = tl.where(mask, cur, 0.0)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        if n == 0:
            return x.reshape(-1).clone()
        BLOCK_SIZE = max(16, triton.next_power_of_2(n))
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _add_sort_kernel[grid](x, out, n, self.scalar, BLOCK_SIZE=BLOCK_SIZE)
        return out
