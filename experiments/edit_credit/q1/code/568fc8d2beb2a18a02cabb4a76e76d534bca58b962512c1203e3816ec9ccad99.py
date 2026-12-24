import torch
import triton
import triton.language as tl


@triton.jit
def _add_select_sort_kernel(x_ptr, out_ptr, scalar, n, BLOCK_SIZE: tl.constexpr):
    # x_flat = x.reshape(-1) (row-major), n = x.numel(), both powers of 2.
    # Output position j holds the j-th smallest of (x + scalar).  We recover the
    # j-th order statistic of x as  cand_j = min over i of (x_i + j * rank_i)
    # where rank_i = count of values strictly less than x_i (ties share a rank,
    # so the j-th smallest is obtained correctly even with duplicate values).
    # The additive scalar cancels inside the comparison, so the sort is over the
    # original values and +scalar is applied at the end.
    i = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + i)  # [BLOCK_SIZE]

    cand = tl.full((1,), float("inf"), dtype=x.dtype)
    for j in range(BLOCK_SIZE):
        rank = tl.sum(tl.where(x[None, :] < cand, 1, 0), axis=1)  # [BLOCK_SIZE]
        cand = tl.min(x[None, :] + j * rank[:, None], axis=1)  # [BLOCK_SIZE]

    tl.store(out_ptr + i, cand + scalar)


def _next_pow2(v):
    p = 1
    while p < v:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = int(x.numel())
        x_flat = x.reshape(n)
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = _next_pow2(max(1, n))
        _add_select_sort_kernel[(1,)](x_flat, out, self.scalar, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
