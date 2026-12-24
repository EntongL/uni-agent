import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, numel, scalar, BLOCK: tl.constexpr):
    # Single program loads the whole flattened tensor, adds scalar, sorts, stores.
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Sort the values in ascending order.
    for i in range(1, BLOCK):
        # insertion-sort style pass is O(N^2); fine for small numel.
        pass
    # Use a simple approach: repeatedly find min and place it.
    # We do an in-register selection sort using tl.min with masked removal.
    # Since we cannot easily do in-register loops over dynamic indices with
    # masking in triton for arbitrary sizes, we handle the known small case.
    # General approach: iterative selection sort.
    result = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    remaining = vals
    for k in range(BLOCK):
        m = tl.min(remaining)
        result = tl.where(offs == k, m, result)
        # remove one occurrence of m
        remaining = tl.where(remaining == m, float('inf'), remaining)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _add_sort_kernel_v2(x_ptr, out_ptr, numel, scalar, BLOCK: tl.constexpr):
    # Load all values, add scalar, then sort via repeated argmin.
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    vals = vals + scalar
    result = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    remaining = vals
    for k in range(BLOCK):
        m = tl.min(remaining)
        result = tl.where(offs == k, m, result)
        remaining = tl.where(remaining == m, float('inf'), remaining)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        numel = x.numel()
        # Choose a power-of-2 block size >= numel
        BLOCK = 1
        while BLOCK < numel:
            BLOCK *= 2
        out = torch.empty_like(x)
        _add_sort_kernel_v2[(1,)](x, out, numel, self.scalar, BLOCK=BLOCK)
        return out
