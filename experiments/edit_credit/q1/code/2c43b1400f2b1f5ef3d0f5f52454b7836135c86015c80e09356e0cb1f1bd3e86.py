import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    """Add ``scalar`` to every element of the flattened input and write the
    ascending-sorted values back into ``out`` (a single 1-D tensor).

    The whole vector lives in one program's register tile (grid of 1).  A
    selection sort repeatedly finds the smallest remaining value with
    ``tl.min``, locates its first surviving position with a one-hot ``tl.sum``
    (each original index is unique, so at most one lane matches), and scatters
    that value into ``sorted_vals`` at the next free slot.  Padded lanes beyond
    ``n`` are masked to ``+inf`` so they sink to the end and never displace
    real data.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    x = x + scalar
    x = tl.where(mask, x, float("inf"))

    sorted_vals = tl.zeros((BLOCK,), dtype=x.dtype)
    for i in range(BLOCK):
        m = tl.min(x)
        is_min = x == m
        slot = tl.sum(tl.where(is_min, offs, 0))
        sorted_vals = tl.where(offs == slot, m, sorted_vals)
        x = tl.where(is_min, float("inf"), x)

    tl.store(out_ptr + offs, sorted_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        # torch.sort flattens to 1-D, so the reference output is 1-D.
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(n)
        _add_sort_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
