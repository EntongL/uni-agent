import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, numel, scalar, BLOCK: tl.constexpr):
    # Load all values into a register, add scalar, sort, store.
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Selection sort: repeatedly extract the minimum.
    result = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    remaining = vals
    for k in range(BLOCK):
        m = tl.min(remaining)
        result = tl.where(offs == k, m, result)
        # Remove one occurrence of the minimum value.
        remaining = tl.where(remaining == m, float('inf'), remaining)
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
