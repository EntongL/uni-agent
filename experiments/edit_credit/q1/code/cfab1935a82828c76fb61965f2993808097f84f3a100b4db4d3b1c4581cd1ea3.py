import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _median_kernel(data_ptr, result_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Find exact median using a binary search on the value range [-1, 1].
    # Tanh output is in (-1, 1). We binary search for the value v such that
    # count(<= v) >= n/2 and count(< v) <= n/2.
    # For even n: median = (a[n/2-1] + a[n/2]) / 2 in sorted order.
    # We find the two middle order statistics.

    total = n_elements
    if total % 2 == 0:
        k_low = total // 2 - 1   # 0-indexed position of lower middle
        k_high = total // 2      # 0-indexed position of upper middle
    else:
        k_low = total // 2
        k_high = total // 2

    # Binary search for the (k+1)-th smallest value (i.e., the value at 0-indexed position k)
    # We search in [-1, 1] with enough iterations for float32 precision.
    # 30 iterations gives ~1e-9 relative precision which is more than enough.

    # Find k_low-th smallest (0-indexed), i.e., (k_low+1)-th smallest
    lo = -1.0
    hi = 1.0
    for _ in range(64):
        mid = (lo + hi) / 2.0
        # Count elements <= mid
        count_le = tl.zeros((1,), dtype=tl.int32)
        for start in range(0, n_elements, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            vals = tl.load(data_ptr + offs, mask=mask, other=2.0)
            count_le += tl.sum(tl.where(vals <= mid, 1, 0).to(tl.int32))
        if count_le[0] > k_low:
            hi = mid
        else:
            lo = mid

    val_low = hi  # This is approximately the (k_low+1)-th smallest

    # Find k_high-th smallest
    lo = -1.0
    hi = 1.0
    for _ in range(64):
        mid = (lo + hi) / 2.0
        count_le = tl.zeros((1,), dtype=tl.int32)
        for start in range(0, n_elements, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            vals = tl.load(data_ptr + offs, mask=mask, other=2.0)
            count_le += tl.sum(tl.where(vals <= mid, 1, 0).to(tl.int32))
        if count_le[0] > k_high:
            hi = mid
        else:
            lo = mid

    val_high = hi

    result = (val_low + val_high) / 2.0
    tl.store(result_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        result = torch.empty(1, device=x.device, dtype=x.dtype)
        MEDIAN_BLOCK = 4096
        _median_kernel[(1,)](out, result, n_elements, BLOCK_SIZE=MEDIAN_BLOCK)
        return result[0]
