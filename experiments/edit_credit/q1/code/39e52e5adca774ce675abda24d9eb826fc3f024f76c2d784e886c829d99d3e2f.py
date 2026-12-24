import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, scalar_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """One program handles the whole tensor: load x, add the scalar, sort the
    flat values in ascending order with an in-register bitonic sort, and store."""
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    scalar = tl.load(scalar_ptr)
    y = x + scalar

    # ---- in-register bitonic sort (ascending) ----
    stage = 1
    while stage <= BLOCK_SIZE:
        k = stage // 2
        while k >= 1:
            partner = y ^ k
            y = tl.where(y < partner, y, partner)
            k = k // 2
        stage = stage * 2

    tl.store(out_ptr + offs, y)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous().reshape(-1)
        N = x.numel()
        out = torch.empty_like(x)
        scalar_t = torch.full((1,), float(self.scalar), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        _add_sort_kernel[(1,)](x, scalar_t, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
