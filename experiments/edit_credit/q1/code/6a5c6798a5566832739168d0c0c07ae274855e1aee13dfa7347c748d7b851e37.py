import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_remainder_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    C, G, CHW, HW,
    eps,
    CPG,  # channels per group = C // G
    BLOCK_SIZE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)

    # Accumulate mean/var over all channels in this group (CPG channels, HW elems each).
    sum_acc = tl.zeros((), dtype=tl.float32)
    sumsq_acc = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    for ch in tl.static_range(CPG):
        c = pid_g * CPG + ch
        base = x_ptr + (pid_n * C + c) * HW
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        sum_acc += tl.sum(x, 0)
        sumsq_acc += tl.sum(x * x, 0)

    cnt = CPG * HW
    mean = sum_acc / cnt
    var = sumsq_acc / cnt - mean * mean
    rstd = tl.rsqrt(var + eps)

    # Write the group's channels, applying weight/bias per channel and remainder(x, 2.0).
    for ch in tl.static_range(CPG):
        c = pid_g * CPG + ch
        base = x_ptr + (pid_n * C + c) * HW
        x = tl.load(base + offs, mask=mask).to(tl.float32)
        w = tl.load(weight_ptr + c).to(tl.float32)
        b = tl.load(bias_ptr + c).to(tl.float32)
        y = (x - mean) * rstd * w + b

        # torch.remainder(y, 2.0), fmod-based definition (sign follows dividend)
        q = tl.floor(y / 2.0)
        r = y - q * 2.0
        r = tl.where(r < 0.0, r + 2.0, r)
        r = tl.where((r < 0.0) & (y >= 0.0), 0.0, r)
        r = tl.where((r >= 2.0) & (y < 0.0), 0.0, r)

        obase = out_ptr + (pid_n * C + c) * HW
        tl.store(obase + offs, r.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)
        self.num_channels = num_channels
        self.num_groups = num_groups

    def forward(self, x):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W
        G = self.num_groups
        CPG = C // G
        eps = self.group_norm.eps
        weight = self.group_norm.weight
        bias = self.group_norm.bias

        grid = (N, G)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        _groupnorm_remainder_kernel[grid](
            x, weight, bias, out,
            C, G, C * HW, HW,
            eps, CPG,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
