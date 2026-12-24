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

    # Rank of element i in the ascending order: count elements strictly
    # smaller, plus (for exact ties) the smaller original positions, so the
    # ranks form a permutation of 0..BLOCK-1.
    smaller = (x[None, :] < x[:, None]) & mask[None, :]          # (BLOCK, BLOCK)
    tie = (x[None, :] == x[:, None]) & (j[None, :] < i[:, None]) & mask[None, :]
    rank = tl.sum((smaller | tie).to(x.dtype), axis=1)           # (BLOCK,)

    out_idx = offs + rank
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
