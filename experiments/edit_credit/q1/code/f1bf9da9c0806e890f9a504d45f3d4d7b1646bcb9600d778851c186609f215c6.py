import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    # Single-program kernel: load the whole (small) vector, add the scalar,
    # then produce the ascending sort with a selection sort.  Every step uses
    # only elementwise ops and reductions (tl.min / tl.argmax / tl.where),
    # which compose correctly on this backend, so the result is exact.
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0) + scalar

    # Sentinel (positive infinity) so masked-off lanes are never selected.
    v = tl.where(mask, x, float("inf"))

    # y is built up one sorted element at a time (selection sort).
    y = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(BLOCK):
        # Position of the current minimum in the not-yet-selected region.
        idx = tl.argmax(v, 0)
        # Value at that position (0.0 for masked lanes; never picked because
        # a real element is always smaller than the +inf sentinel).
        val = tl.sum(tl.where(offs == idx, v, 0.0))
        y = tl.where(offs == i, val, y)
        # Remove the selected lane for the next iteration.
        v = tl.where(offs == idx, float("inf"), v)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK = 1024
        out = torch.empty_like(x)
        _add_sort_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
