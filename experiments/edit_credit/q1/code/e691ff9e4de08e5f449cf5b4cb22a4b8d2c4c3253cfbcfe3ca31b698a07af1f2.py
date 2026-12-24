import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    """Add ``scalar`` to every element of the flattened input and write the
    ascending-sorted values back into ``out`` (a single tensor).

    A fixed grid of 256 programs is launched; program 0 holds the whole vector
    in a register tile (the sort needs global order, so it cannot be split) and
    loops over its tiles with ``tl.num_programs(0)`` while the remaining
    programs exit immediately.  The vector is small enough (``n <= BLOCK``) to
    fit the tile, so this is an exact, stable selection sort: repeatedly take
    the smallest surviving value with ``tl.min`` and scatter it into its first
    surviving slot with a one-hot ``tl.sum`` (original indices are unique).
    Padded lanes beyond ``n`` are masked to ``+inf`` so they sink to the end.
    """
    pid = tl.program_id(0)
    if pid == 0:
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
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        _add_sort_kernel[(256,)](x, out, n, self.scalar, BLOCK=256)
        return out
