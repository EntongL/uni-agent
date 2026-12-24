import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_remainder_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, num_channels, hw, num_groups, eps,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (batch, group) pair.
    # group g covers channels [g*C/G, (g+1)*C/G)
    b = tl.program_id(0)
    g = tl.program_id(1)

    channels_per_group = num_channels // num_groups
    ch_start = g * channels_per_group
    ch_end = ch_start + channels_per_group

    # Compute mean and variance over the group: sum over channels and hw
    # Total elements in group = channels_per_group * hw
    total = channels_per_group * hw
    # We'll iterate over channels, and for each channel iterate over hw in blocks
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for ch in range(ch_start, ch_end):
        for hw_start in range(0, hw, BLOCK_HW):
            hw_off = hw_start + tl.arange(0, BLOCK_HW)
            mask = hw_off < hw
            vals = tl.load(x_ptr + b * num_channels * hw + ch * hw + hw_off,
                           mask=mask, other=0.0).to(tl.float32)
            s += tl.sum(vals)
            sq += tl.sum(vals * vals)

    mean = s / total
    var = sq / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Normalize and apply remainder
    for ch in range(ch_start, ch_end):
        w = tl.load(weight_ptr + ch).to(tl.float32)
        bval = tl.load(bias_ptr + ch).to(tl.float32)
        for hw_start in range(0, hw, BLOCK_HW):
            hw_off = hw_start + tl.arange(0, BLOCK_HW)
            mask = hw_off < hw
            vals = tl.load(x_ptr + b * num_channels * hw + ch * hw + hw_off,
                           mask=mask, other=0.0).to(tl.float32)
            normalized = (vals - mean) * rstd * w + bval
            # torch.remainder: result has same sign as divisor (2.0), so always in [0, 2)
            result = normalized - 2.0 * tl.floor(normalized / 2.0)
            tl.store(out_ptr + b * num_channels * hw + ch * hw + hw_off,
                     result.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        num_channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        grid = (batch_size, self.num_groups)
        _groupnorm_remainder_kernel[grid](
            x, self.weight, self.bias, out,
            batch_size, num_channels, hw, self.num_groups, self.eps,
            BLOCK_HW=128,
        )
        return out
