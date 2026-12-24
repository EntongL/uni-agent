import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    half,
    full,
    total_elems,
    BLOCK: tl.constexpr,
):
    # Reference: out = cat(glu(x1), glu(x2), dim=GLU), inputs guaranteed
    # contiguous in forward().  Walking the output row-major, for each element
    # the GLU-axis coordinate is g = o % full and the remainder (all other axes)
    # is rem = o // full.  The two GLU halves occupy the first `half` positions
    # (g < half, from x1) and the last `half` (g >= half, from x2).  In both
    # cases the a/b pair lives at the same `rem`, at GLU coordinates g0 = g %
    # half, so the partner b is `half` GLU-steps further: in contiguous memory
    # that is a flat offset of `half * stride`, stride = full - 1 (elements).
    #   value = a * sigmoid(b), taken from x1 for g < half else from x2.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    stride = full - 1
    for start in range(pid * BLOCK, total_elems, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_elems
        g = offs % full
        rem = offs // full
        g0 = g % half
        is_x1 = g < half
        base = rem * stride + g0 * stride
        a = tl.load(x1_ptr + base, mask=mask, other=0.0)
        b = tl.load(x1_ptr + base + half * stride, mask=mask, other=0.0)
        a2 = tl.load(x2_ptr + base, mask=mask, other=0.0)
        b2 = tl.load(x2_ptr + base + half * stride, mask=mask, other=0.0)
        val1 = a * tl.sigmoid(b)
        val2 = a2 * tl.sigmoid(b2)
        val = tl.where(is_x1, val1, val2)
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        # The reference is layout-invariant (GLU and cat both preserve the
        # tensor layout), so flattening to a contiguous copy is safe: if the
        # inputs are already contiguous this is a no-op and the flat index of
        # every element equals its row-major position, which the kernel relies
        # on.  Making them contiguous also removes any non-contiguity that would
        # otherwise cause out-of-bounds reads.
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        shape = x1.shape
        full = shape[self.dim]
        half = full // 2
        out_shape = list(shape)
        out_shape[self.dim] = full  # cat of two GLU outputs (each size half)
        out = torch.empty(out_shape, dtype=x1.dtype, device=x1.device)
        total_elems = out.numel()
        if total_elems == 0:
            return out
        BLOCK = 1024
        grid = (256,)
        _glu_cat_kernel[grid](
            x1,
            x2,
            out,
            half,
            full,
            total_elems,
            BLOCK=BLOCK,
        )
        return out
