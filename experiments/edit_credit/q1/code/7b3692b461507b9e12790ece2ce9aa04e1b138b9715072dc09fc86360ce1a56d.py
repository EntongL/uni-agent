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
    # strides (in elements) for the GLU axis and for the output dim
    stride_x,
    stride_out,
    total_elems,
    BLOCK: tl.constexpr,
):
    # Reference: out = cat(glu(x1), glu(x2), dim=GLU)
    #   glu(x) = x_a * sigmoid(x_b), where x_a / x_b are the two halves of x
    #   along the GLU axis.  x_a[k] and x_b[k] share every other coordinate and
    #   differ only along the GLU axis (x_b sits `half` steps further along it).
    #
    # Walk the OUTPUT tensor row-major.  For each output element at linear index
    # `o`, the GLU-axis coordinate is g = o % full, the remainder (all other
    # axes) is rem = o // full.  The two GLU halves occupy the first `half`
    # positions (g < half) and the last `half` (g >= half).  In both cases the
    # a/b pair lives at the same `rem`, at GLU coordinates g0 = g % half, so:
    #   a  = x[rem, g0]        = x_ptr + rem * stride_x + g0 * stride_x
    #   b  = x[rem, g0 + half] = a_ptr + half * stride_x
    #   value = a * sigmoid(b), taken from x1 for g < half else from x2.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, total_elems, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_elems
        g = offs % full
        rem = offs // full
        g0 = g % half
        is_x1 = g < half
        base = rem * stride_x + g0 * stride_x
        a = tl.load(x1_ptr + base, mask=mask, other=0.0)
        b = tl.load(x1_ptr + base + half * stride_x, mask=mask, other=0.0)
        a2 = tl.load(x2_ptr + base, mask=mask, other=0.0)
        b2 = tl.load(x2_ptr + base + half * stride_x, mask=mask, other=0.0)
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
        shape = x1.shape
        ndim = len(shape)
        full = shape[self.dim]
        half = full // 2
        # contiguous (row-major) stride of the GLU axis and of the output dim
        stride_x = 1
        for i in range(self.dim + 1, ndim):
            stride_x *= shape[i]
        stride_out = stride_x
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
            stride_x,
            stride_out,
            total_elems,
            BLOCK=BLOCK,
        )
        return out
