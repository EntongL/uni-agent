import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    in_half,
    total_elems,
    BLOCK: tl.constexpr,
):
    # x1, x2 have shape (..., 2*in_half, ...). GLU along the channel dim
    # splits into a (first half) and b (second half) and returns a * sigmoid(b).
    # Output is the concatenation of glu(x1) and glu(x2) along that dim,
    # so out[..., 0:in_half, ...]  = glu(x1)
    #    out[..., in_half:2*in_half, ...] = glu(x2)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, total_elems, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_elems
        # linear channel index (within the 2*in_half axis) and remainder
        lin = offs % (2 * in_half)
        rem = offs // (2 * in_half)
        first = lin < in_half
        src = tl.where(first, 0, 1)
        idx = rem * (2 * in_half) + lin
        a = tl.load(x1_ptr + idx, mask=mask, other=0.0)
        b = tl.load(x1_ptr + idx + in_half, mask=mask, other=0.0)
        a2 = tl.load(x2_ptr + idx, mask=mask, other=0.0)
        b2 = tl.load(x2_ptr + idx + in_half, mask=mask, other=0.0)
        res1 = a * tl.sigmoid(b)
        res2 = a2 * tl.sigmoid(b2)
        val = tl.where(src == 0, res1, res2)
        out_idx = rem * (2 * in_half) + lin + src * in_half
        tl.store(out_ptr + out_idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        shape = x1.shape
        in_half = shape[self.dim] // 2
        out_shape = list(shape)
        out_shape[self.dim] = in_half * 2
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
            in_half,
            total_elems,
            BLOCK=BLOCK,
        )
        return out
