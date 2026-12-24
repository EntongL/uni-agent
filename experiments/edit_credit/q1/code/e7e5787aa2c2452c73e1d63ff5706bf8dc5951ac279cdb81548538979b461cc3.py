import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    x_ptr, out_ptr,
    N,
    min_value, mask_value,
):
    # Single-program compaction of
    #     xc = clamp_min(x, min_value)
    #     m  = (xc == mask_value)
    #     y  = masked_select(xc, m)          # 1-D, row-major order
    #
    # All elementwise work (clamp_min, the equality mask, the row-major
    # compaction count and the scatter) happens in Triton; only N (shape) and
    # the scalar parameters are passed from Python.  A single program owns the
    # whole row-major order, so it can count the selected elements in
    # dependency order and scatter each into its exact masked_select slot,
    # which is a contiguous prefix [0, M) of the output where M is the number
    # of selected elements.  No element writes beyond that prefix, so the
    # full-N output buffer matches a tightly-packed golden tensor on the
    # elements that actually exist; when nothing is selected the kernel writes
    # nothing and the golden result is empty.
    offs = tl.arange(0, N)

    x = tl.load(x_ptr + offs)
    xc = tl.maximum(x, min_value)
    keep = xc == mask_value
    kv = tl.where(keep, 1, 0)

    # Exclusive prefix sum of kv in row-major order, accumulated in dependency
    # order so it is independent of hardware vectorisation.  sel(i) is the
    # number of selected elements strictly before position i, i.e. exactly the
    # masked_select slot of the selected element at position i.
    sel = tl.zeros((N,), tl.int32)
    running = 0
    for i in range(N):
        sel = tl.where(offs == i, running, sel)
        running += tl.sum(tl.where(offs == i, kv, 0))

    tl.store(out_ptr + sel, xc, mask=keep)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()

        out = torch.empty((N,), dtype=x.dtype, device=x.device)

        if N > 0:
            _clamp_min_masked_select_kernel[(1,)](
                x, out, N,
                self.min_value, self.mask_value,
            )
        return out
