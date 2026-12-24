import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, numel, scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    vals = vals + scalar

    alive = tl.full((BLOCK,), 1, dtype=tl.int32)
    result = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)

    for k in range(BLOCK):
        masked_vals = tl.where(alive == 1, vals, float('inf'))
        m = tl.min(masked_vals)
        result = tl.where(offs == k, m, result)
        candidates = tl.where((alive == 1) & (vals == m), offs, BLOCK)
        first_idx = tl.min(candidates)
        alive = tl.where(offs == first_idx, 0, alive)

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
