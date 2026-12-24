import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, N, scalar, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    x = x + scalar

    i = tl.arange(0, BLOCK)
    j = tl.arange(0, BLOCK)

    # rank[j] (ascending rank of element j): count elements strictly smaller
    # than x[j], plus (for exact ties) the smaller original positions, so the
    # ranks form a permutation of 0..BLOCK-1. Kept as an int32 vector so it
    # can be used directly as a store index.
    smaller = (x[:, None] < x[None, :]) & mask[:, None]          # (BLOCK, BLOCK)
    tie = (x[:, None] == x[None, :]) & (i[:, None] < j[None, :]) & mask[:, None]
    cnt = tl.where(smaller | tie, 1, 0)                          # int32 (BLOCK, BLOCK)
    rank = tl.sum(cnt, axis=0)                                   # int32 (BLOCK,) vector

    out_idx = pid * BLOCK + rank
    tl.store(OUT + out_idx, x, mask=out_idx < N)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        if n > 0:
            BLOCK = max(16, triton.next_power_of_2(n))
            if BLOCK > 4096:
                BLOCK = 4096
            grid = (triton.cdiv(n, BLOCK),)
            _add_sort_kernel[grid](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
