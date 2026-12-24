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
    # x1, x2 have shape S with S[dim] = full = 2*half. GLU along the dim axis
    # splits each row into a (first half) and b (second half) -> a * sigmoid(b),
    # producing a tensor with S[dim] = half. Output concatenates glu(x1) and
    # glu(x2) along that axis, so S[dim] = 2*half = full.
    # We iterate over all flat positions of the OUTPUT (size full per row):
    #   out row index k in [0, full):
    #     k < half            -> glu(x1) first half  = x1[a] * sigmoid(x1[b])
    #     k in [half, 2*half)  -> glu(x2) second half = x2[a] * sigmoid(x2[b])
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, total_elems, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_elems
        # linear index along the dim axis and remainder over the other axes
        lin = offs % full
        rem = offs // full
        is_x1 = lin < half
        # index of a (first-half) and b (second-half) within one input row
        a_lin = tl.where(is_x1, lin, lin - half)
        b_lin = a_lin + half
        base = rem * full
        a = tl.load(x1_ptr + base + a_lin, mask=mask, other=0.0)
        b = tl.load(x1_ptr + base + b_lin, mask=mask, other=0.0)
        a2 = tl.load(x2_ptr + base + a_lin, mask=mask, other=0.0)
        b2 = tl.load(x2_ptr + base + b_lin, mask=mask, other=0.0)
        res1 = a * tl.sigmoid(b)
        res2 = a2 * tl.sigmoid(b2)
        val = tl.where(is_x1, res1, res2)
        out_idx = rem * full + lin
        tl.store(out_ptr + out_idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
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
