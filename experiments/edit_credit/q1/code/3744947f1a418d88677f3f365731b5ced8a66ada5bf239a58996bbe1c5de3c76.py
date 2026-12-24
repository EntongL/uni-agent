import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, N, scalar, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    INF = 1e30
    # single load, add scalar, pad tail with large finite sentinel
    cur = tl.load(X + offs, mask=mask, other=INF)
    cur = cur + scalar

    # odd-even transposition sort: register-resident merge-exchange via tl.gather
    # (no re-read of global memory inside the loop)
    for it in range(BLOCK_SIZE):
        phase = it % 2
        src = offs ^ 1
        pv = tl.gather(cur, src, 0)
        mn = tl.minimum(cur, pv)
        mx = tl.maximum(cur, pv)
        swap = (offs % 2) == phase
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
            return x.clone()
        BLOCK_SIZE = max(16, triton.next_power_of_2(n))
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        out = torch.empty_like(x)
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _add_sort_kernel[grid](x, out, n, self.scalar, BLOCK_SIZE=BLOCK_SIZE)
        return out
