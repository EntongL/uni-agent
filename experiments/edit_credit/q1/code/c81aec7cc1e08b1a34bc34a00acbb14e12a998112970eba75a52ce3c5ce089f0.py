import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, N, BLOCK: tl.constexpr):
    # Load the full (small) flattened vector, add scalar, sort ascending.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    x = x + scalar
    # Sort ascending via iterative min extraction.
    for i in range(0, N):
        m = tl.min(x)
        # write the i-th smallest to out
        tl.store(out_ptr + i, m)
        # remove one occurrence of the minimum
        x = tl.where(x == m, float('inf'), x)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        _add_sort_kernel[(1,)](x, out, self.scalar, n, BLOCK=BLOCK)
        return out
