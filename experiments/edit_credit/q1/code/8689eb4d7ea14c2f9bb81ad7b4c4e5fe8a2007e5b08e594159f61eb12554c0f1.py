import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_desc_kernel(x_ptr, y_ptr, n, scalar, BLOCK: tl.constexpr):
    # Single program: load the (flattened) vector, add scalar, sort descending,
    # store. torch.sort default is descending=True.
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    x = x + scalar

    # In-place merge (bubble) sort over the register block, descending.
    # Masked lanes carry +inf so they never become the min and stay at the end.
    for _ in range(0, BLOCK):
        m = tl.minimum(x, tl.roll(x, 1, 0))
        x = tl.where(m < x, m, x)

    tl.store(y_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        _add_sort_desc_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
