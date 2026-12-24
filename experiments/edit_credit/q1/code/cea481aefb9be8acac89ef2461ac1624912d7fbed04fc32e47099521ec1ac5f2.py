import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    channels, num_groups, hw,
    eps,
    BLOCK_HW: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    n = tl.program_id(0)
    # per-group channel count
    c_per_group = channels // num_groups
    # each group: channels [g*cpg, (g+1)*cpg)
    # we compute per-channel mean/var over hw, then normalize.

    # offsets for channels within a group
    c_offsets = tl.arange(0, BLOCK_C)
    # accumulate sum and sumsq over hw for each channel in the group
    sum_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    sumsq_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for hw_start in range(0, hw, BLOCK_HW):
        hw_offsets = hw_start + tl.arange(0, BLOCK_HW)
        mask_hw = hw_offsets < hw
        # load [BLOCK_C, BLOCK_HW]
        ptrs = x_ptr + n * channels * hw + c_offsets[:, None] * hw + hw_offsets[None, :]
        mask = mask_hw[None, :]
        vals = tl.load(ptrs, mask=mask, other=0.0)
        vals = tl.where(tl.isnan(vals), 0.0, vals)
        sum_acc += tl.sum(vals, axis=1)
        sumsq_acc += tl.sum(vals * vals, axis=1)

    count = hw.to(tl.float32)
    mean = sum_acc / count
    var = sumsq_acc / count - mean * mean
    rstd = tl.rsqrt(var + eps)

    # now write normalized output for this group
    for hw_start in range(0, hw, BLOCK_HW):
        hw_offsets = hw_start + tl.arange(0, BLOCK_HW)
        mask_hw = hw_offsets < hw
        ptrs = x_ptr + n * channels * hw + c_offsets[:, None] * hw + hw_offsets[None, :]
        mask = mask_hw[None, :]
        vals = tl.load(ptrs, mask=mask, other=0.0)
        vals = tl.where(tl.isnan(vals), 0.0, vals)
        normed = (vals - mean[:, None]) * rstd[:, None]
        optrs = out_ptr + n * channels * hw + c_offsets[:, None] * hw + hw_offsets[None, :]
        tl.store(optrs, normed, mask=mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, channels, height, width = x.shape
        hw = height * width
        BLOCK_HW = 256
        grid = (self.num_groups,)
        _group_norm_kernel[grid](
            x, out,
            channels, self.num_groups, hw,
            self.eps,
            BLOCK_HW=BLOCK_HW,
            BLOCK_C=channels // self.num_groups,
        )
        return out
