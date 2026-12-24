import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clamp_min_kernel(X, OUT,
                           M, N,
                           k: tl.constexpr,
                           min_val,
                           BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)

    # Iteratively extract top-k max values (descending), like torch.topk.
    # Keep a running "alive" mask; once an element is selected, mask it out.
    alive = tl.full((BLOCK_N,), 1, tl.int1)
    for i in tl.static_range(k):
        cand = tl.where(alive, x, float("-inf"))
        mval = tl.max(cand)
        is_sel = (alive) & (x == mval)
        cv = tl.maximum(mval, min_val)
        out_off = row * k + i
        tl.store(OUT + out_off, cv)
        # remove exactly one lowest-index occurrence to match multiset semantics
        sel_idx = tl.where(is_sel, offs, BLOCK_N)
        first_sel = tl.min(sel_idx)
        alive = alive & ~(offs == first_sel)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, self.k), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _topk_clamp_min_kernel[(M,)](x, out, M, N, self.k, self.min_val, BLOCK_N=BLOCK_N)
        return out
