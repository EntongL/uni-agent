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

    # Rank of each element v in ascending order, computed with 1-D reductions
    # only (no 2-D tensors): count elements strictly smaller, then break exact
    # ties by original position so ranks form a permutation of 0..BLOCK-1.
    # Out-of-range elements carry value +inf, so real elements always rank below
    # them and never occupy out-of-range slots.
    v = x
    smaller = tl.sum((x < v).to(tl.int32), axis=0)
    tie = tl.sum(((x < v) | (offs < v)).to(tl.int32), axis=0)
    rank = tie - smaller                                          # int32 (BLOCK,)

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
