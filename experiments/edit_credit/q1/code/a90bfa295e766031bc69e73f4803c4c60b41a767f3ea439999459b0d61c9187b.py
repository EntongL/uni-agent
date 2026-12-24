import torch
import triton
import triton.language as tl


@triton.jit
def _compare_swap(v, i, j, ascending):
    """Compare elements at positions i and j in vector v, swap if out of order."""
    vi = tl.sum(tl.where(tl.arange(0, 8) == i, v, 0))
    vj = tl.sum(tl.where(tl.arange(0, 8) == j, v, 0))
    if ascending:
        lo = tl.minimum(vi, vj)
        hi = tl.maximum(vi, vj)
    else:
        lo = tl.maximum(vi, vj)
        hi = tl.minimum(vi, vj)
    v = tl.where(tl.arange(0, 8) == i, lo, v)
    v = tl.where(tl.arange(0, 8) == j, hi, v)
    return v


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n_elements, scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf')) + scalar

    # Bitonic sort network for 8 elements (ascending)
    # Stage 1: sort pairs (0,1), (2,3), (4,5), (6,7) ascending
    vals = _compare_swap(vals, 0, 1, True)
    vals = _compare_swap(vals, 2, 3, True)
    vals = _compare_swap(vals, 4, 5, True)
    vals = _compare_swap(vals, 6, 7, True)
    # Stage 2: sort groups of 4: (0,2),(1,3) asc; (4,6),(5,7) asc
    vals = _compare_swap(vals, 0, 2, True)
    vals = _compare_swap(vals, 1, 3, True)
    vals = _compare_swap(vals, 4, 6, True)
    vals = _compare_swap(vals, 5, 7, True)
    # Stage 3: merge two sorted groups of 4 into sorted group of 8
    # (0,4) asc, (1,5) asc, (2,6) asc, (3,7) asc
    vals = _compare_swap(vals, 0, 4, True)
    vals = _compare_swap(vals, 1, 5, True)
    vals = _compare_swap(vals, 2, 6, True)
    vals = _compare_swap(vals, 3, 7, True)
    # Final: sort within halves
    vals = _compare_swap(vals, 0, 2, True)
    vals = _compare_swap(vals, 1, 3, True)
    vals = _compare_swap(vals, 4, 6, True)
    vals = _compare_swap(vals, 5, 7, True)
    # Final merge
    vals = _compare_swap(vals, 0, 1, True)
    vals = _compare_swap(vals, 2, 3, True)
    vals = _compare_swap(vals, 4, 5, True)
    vals = _compare_swap(vals, 6, 7, True)

    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1
        while BLOCK < n_elements:
            BLOCK *= 2
        # Cap BLOCK at 8 for the sorting network
        if BLOCK > 8:
            BLOCK = 8
        grid = (1,)
        _add_sort_kernel[grid](x, out, n_elements, self.scalar, BLOCK=BLOCK)
        return out
