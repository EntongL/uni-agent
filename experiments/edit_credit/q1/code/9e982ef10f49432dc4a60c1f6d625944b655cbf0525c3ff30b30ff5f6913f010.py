import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, numel, scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    vals = vals + scalar

    # Add a tiny index-based epsilon to break ties for duplicate values.
    # This ensures each element has a unique "sort key".
    # epsilon = (offs + 1) * 1e-6, which is small enough not to affect
    # the actual value comparison for reasonable inputs.
    eps = (offs + 1) * 1e-6
    sort_keys = tl.where(mask, vals + eps, float('inf'))

    # Sequential extraction: for k in range(BLOCK), find min of remaining.
    # Since all sort_keys are now unique (due to epsilon), we can simply
    # remove the exact match each time.
    result = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    remaining = sort_keys

    for k in range(BLOCK):
        m = tl.min(remaining)
        # The actual value is m minus its epsilon contribution.
        # Find which index has this min value to get the epsilon.
        # Actually, we can just store m and subtract the epsilon later.
        # But we don't know which index... Let's store the raw value instead.
        # Find the index of the min:
        min_idx = tl.min(tl.where(remaining == m, offs, BLOCK))
        # Get the original value (without epsilon) at that index
        orig_val = tl.min(tl.where(offs == min_idx, vals, 0.0))
        result = tl.where(offs == k, orig_val, result)
        # Remove this element
        remaining = tl.where(offs == min_idx, float('inf'), remaining)

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        numel = x.numel()
        BLOCK = 1
        while BLOCK < numel:
            BLOCK *= 2
        out = torch.empty(numel, dtype=x.dtype, device=x.device)
        _add_sort_kernel[(1,)](x, out, numel, self.scalar, BLOCK=BLOCK)
        return out
