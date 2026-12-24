import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    x = x + scalar
    # Sort via repeated min extraction (stable enough for correctness)
    for i in range(0, N):
        idx = tl.min(tl.where(offs == i, 0, 1) * 0 + offs, 0)  # placeholder
        # find current min value and its index
        m = tl.min(x, 0)
        # index of first occurrence of min
        eq = (x == m) & (offs >= i)
        first_idx = tl.min(tl.where(eq, offs, N), 0)
        tl.store(out_ptr + i, m)
        # remove by setting to inf
        x = tl.where(offs == first_idx, float('inf'), x)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        _add_sort_kernel[(1,)](x, out, self.scalar, N, BLOCK=BLOCK)
        return out
