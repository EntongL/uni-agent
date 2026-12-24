import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_group_norm_kernel(
    X, OUT,
    N, C, H, W,
    num_groups, cpg, eps,
    HW,
    BLOCK_SIZE: tl.constexpr,
):
    pid_ng = tl.program_id(0)
    n = pid_ng // num_groups
    g = pid_ng % num_groups

    # channel range for this group: [g*cpg, (g+1)*cpg)
    c_start = g * cpg
    # total elements in this group: cpg * HW
    group_size = cpg * HW

    # base pointer for this (n, g)
    # x[n, c, h, w] is at offset n*C*HW + c*HW + hw
    base = X + (n * C + c_start) * HW

    # First pass: compute sum and sum_sq over all elements in the group
    # We iterate over cpg channels, each with HW elements
    _sum = tl.zeros((), dtype=X.dtype.element_ty)
    _sum_sq = tl.zeros((), dtype=X.dtype.element_ty)

    for c_idx in tl.range(cpg):
        c_off = c_idx * HW
        for hw_start in tl.range(0, HW, BLOCK_SIZE):
            hw_off = hw_start + tl.arange(0, BLOCK_SIZE)
            mask = hw_off < HW
            ptrs = base + c_off + hw_off
            vals = tl.load(ptrs, mask=mask)
            lv = tl.log1p(vals)
            _sum += tl.sum(lv)
            _sum_sq += tl.sum(lv * lv)

    mean = _sum / group_size
    var = _sum_sq / group_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Second pass: normalize and store
    out_base = OUT + (n * C + c_start) * HW
    for c_idx in tl.range(cpg):
        c_off = c_idx * HW
        for hw_start in tl.range(0, HW, BLOCK_SIZE):
            hw_off = hw_start + tl.arange(0, BLOCK_SIZE)
            mask = hw_off < HW
            ptrs = base + c_off + hw_off
            optrs = out_base + c_off + hw_off
            vals = tl.load(ptrs, mask=mask)
            lv = tl.log1p(vals)
            normed = (lv - mean) * rstd
            tl.store(optrs, normed, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        cpg = C // self.num_groups
        out = torch.empty_like(x)

        BLOCK_SIZE = 1024
        # Ensure BLOCK_SIZE divides HW or we handle masking (we do handle masking)
        # but for efficiency, pick a block size that divides HW if possible
        # HW = 1024 here, so BLOCK_SIZE=1024 works perfectly
        if HW % BLOCK_SIZE != 0:
            # find largest power of 2 <= HW that divides HW, or just use smaller block
            bs = 1
            while bs * 2 <= HW and HW % (bs * 2) == 0:
                bs *= 2
            BLOCK_SIZE = max(bs, 1)

        grid = (N * self.num_groups,)
        _log1p_group_norm_kernel[grid](
            x, out,
            N, C, H, W,
            self.num_groups, cpg, self.eps,
            HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
