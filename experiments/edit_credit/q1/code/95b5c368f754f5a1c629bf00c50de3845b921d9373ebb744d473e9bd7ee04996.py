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

    # Rank-based ascending sort, entirely in registers (no tl.min, no
    # in-loop store). rank[i] = number of strictly-smaller elements, then
    # break ties by original position so the ranks form a permutation.
    i = tl.arange(0, BLOCK)
    j = tl.arange(0, BLOCK)

    # 2-D tensors (BLOCK, BLOCK): rows = element i, cols = element j.
    # valid_j masks out-of-range elements so they are never "smaller".
    # smaller = x[j] < x[i]; tie-break by (j < i) to make ranks unique.
    smaller = (x[None, :] < x[:, None]) & mask[None, :]
    tie = (j[None, :] < i[:, None])
    lt = smaller | (tie & (x[None, :] == x[:, None]))

    rank = tl.sum(lt.to(x.dtype), axis=1)          # (BLOCK,)

    out_idx = pid * BLOCK + rank                   # destination slot per element
    out_mask = out_idx < N
    tl.debug_barrier()
    tl.store(OUT + out_idx, x, mask=out_mask)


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
