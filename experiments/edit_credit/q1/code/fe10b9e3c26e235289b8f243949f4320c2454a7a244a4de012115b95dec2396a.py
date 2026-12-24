import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n_elements, scalar, BLOCK: tl.constexpr):
    # Load all elements, add scalar, sort using selection sort, store.
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf')) + scalar
    active = tl.where(mask, 1, 0)

    # Build sorted output vector
    sorted_vals = tl.zeros([BLOCK], dtype=tl.float32)

    for i in range(0, BLOCK):
        # Find min among active elements
        candidate = tl.where(active == 1, vals, float('inf'))
        min_val = tl.min(candidate)
        # Place min_val at position i in sorted_vals
        sorted_vals = tl.where(offs == i, min_val, sorted_vals)
        # Deactivate all elements equal to min_val that are active
        is_min = (vals == min_val) & (active == 1)
        active = tl.where(is_min, 0, active)

    tl.store(out_ptr + offs, sorted_vals, mask=mask)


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
        grid = (1,)
        _add_sort_kernel[grid](x, out, n_elements, self.scalar, BLOCK=BLOCK)
        return out
