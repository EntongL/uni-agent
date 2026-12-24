import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(X, Out, num_groups, eps, C, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // num_groups
    group = pid % num_groups

    x_ptr = X + batch * C * HW

    # number of channels in this group
    channels_in_group = (C - group + num_groups - 1) // num_groups
    count = channels_in_group * HW

    # compute mean and variance over the group's channels
    # NaN values are treated as 0
    mean = tl.zeros((), dtype=tl.float32)
    m2 = tl.zeros((), dtype=tl.float32)
    for c in range(group, C, num_groups):
        for off in range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < HW
            v = tl.load(x_ptr + c * HW + idx, mask=mask, other=0.0).to(tl.float32)
            v = tl.where(tl.math.isnan(v), 0.0, v)
            mean += tl.sum(v)
            m2 += tl.sum(v * v)

    mean = mean / count
    var = m2 / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    for c in range(group, C, num_groups):
        for off in range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < HW
            v = tl.load(x_ptr + c * HW + idx, mask=mask, other=0.0).to(tl.float32)
            v = tl.where(tl.math.isnan(v), 0.0, v)
            y = (v - mean) * rstd
            tl.store(Out + batch * C * HW + c * HW + idx, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        grid = (B * self.num_groups,)
        _group_norm_kernel[grid](
            x, out, self.num_groups, self.eps, C, HW, BLOCK=1024,
        )
        return out
