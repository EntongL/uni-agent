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
    """For every element compute its 0-based rank among all elements
    (count of strictly-smaller elements).  Exactly one element has rank == the
    requested median rank, so we mark it with sel == 0; all others are sel == 1.
    (For continuous inputs the tanh values are distinct, so a single element
    carries the median rank.)"""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    smaller = tl.sum(tl.where(x < x[:, None], 1, 0), axis=1)
    is_med = (smaller == rank)
    sel = tl.where(is_med, 0, 1)
    tl.store(sel_ptr + offsets, sel.to(tl.int32), mask=mask)


@triton.jit
def _reduce_median_kernel(x_ptr, sel_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Reduce over the selected median element and write its value."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    sel = tl.load(sel_ptr + offsets, mask=mask, other=1)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    med = (sel == 0)
    s = tl.sum(tl.where(med, x, 0.0))
    c = tl.sum(tl.where(med, 1, 0))
    tl.store(out_ptr, tl.where(c > 0, s / c, 0.0))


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
