import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.math.tanh(x)
    tl.store(y_ptr + offsets, y, mask=mask)


@triton.jit
def _select_median_kernel(x_ptr, sel_ptr, n_elements, rank, BLOCK_SIZE: tl.constexpr):
    """Phase 1: for each element decide (1) is it <= the (rank-1)-th smallest
    (i.e. strictly below the median band), (0) it is inside the median band
    (equal to the median value), (2) it is above it.  The count of 1s is rank-1
    and the count of 2s is n - rank - 1 for a correct rank, so we can recover the
    median value as the average of all elements tagged 0 in phase 2."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    # number of elements strictly smaller than x
    smaller = tl.sum(tl.where(x < x[:, None], 1, 0), axis=1)
    # number of elements strictly greater than x
    greater = tl.sum(tl.where(x > x[:, None], 1, 0), axis=1)
    # band = elements that could be the median given the rank
    is_band = (smaller <= rank) & (greater <= n_elements - rank - 1)
    # band elements are exactly the median value(s)
    is_low = (x < x[:, None]).any(axis=1)
    sel = tl.where(is_band, tl.where(is_low, 1, 0), 2)
    tl.store(sel_ptr + offsets, sel.to(tl.int32), mask=mask)


@triton.jit
def _reduce_median_kernel(x_ptr, sel_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Phase 2: reduce over all band (sel==0) elements; their mean equals the
    torch.median value."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    sel = tl.load(sel_ptr + offsets, mask=mask, other=2)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    band = (sel == 0)
    s = tl.sum(tl.where(band, x, 0.0))
    c = tl.sum(tl.where(band, 1, 0))
    tl.store(out_ptr, tl.where(c > 0, s / c, 0.0))


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        x_flat = x.reshape(-1)
        y = torch.empty_like(x_flat)

        tanh_block = 1024
        tanh_grid = (triton.cdiv(n, tanh_block),)
        _tanh_kernel[tanh_grid](x_flat, y, n, BLOCK_SIZE=tanh_block)

        rank = (n + 1) // 2  # 0-based rank of torch.median for even n
        sel = torch.empty(n, device=x.device, dtype=torch.int32)

        sel_block = 256
        sel_grid = (triton.cdiv(n, sel_block),)
        _select_median_kernel[sel_grid](y, sel, n, rank, BLOCK_SIZE=sel_block)

        out = torch.empty((), device=x.device, dtype=y.dtype)
        _reduce_median_kernel[(1,)](y, sel, out, n, BLOCK_SIZE=sel_block)

        return out
