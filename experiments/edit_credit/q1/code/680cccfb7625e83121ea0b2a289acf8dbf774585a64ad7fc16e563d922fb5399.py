import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C, H, W, G, threshold, eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // G
    g = pid % G

    cpg = C // G
    hwc = H * W
    base = n * (C * H * W) + g * (cpg * hwc)

    # ---- pass 1: sum and sum of squares over the group ----
    _sum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    _sq = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, cpg * hwc, BLOCK_SIZE):
        idx = start + offs
        mask = idx < (cpg * hwc)
        v = tl.load(x_ptr + base + idx, mask=mask)
        m = v >= threshold
        xf = tl.where(m, 1.0, 0.0).to(tl.float32)
        _sum += tl.where(mask, xf, 0.0)
        _sq += tl.where(mask, xf * xf, 0.0)

    count = cpg * hwc
    mean = tl.sum(_sum) / count
    var = tl.sum(_sq) / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- pass 2: normalize and store ----
    for start in range(0, cpg * hwc, BLOCK_SIZE):
        idx = start + offs
        mask = idx < (cpg * hwc)
        v = tl.load(x_ptr + base + idx, mask=mask)
        m = v >= threshold
        xf = tl.where(m, 1.0, 0.0).to(tl.float32)
        xf = (xf - mean) * rstd

        # affine weight/bias indexed by channel within group
        c_in = (idx // hwc) + g * cpg
        w = tl.load(weight_ptr + c_in, mask=mask)
        b = tl.load(bias_ptr + c_in, mask=mask)
        y = xf * w + b
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, threshold, bias_shape):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups, num_channels)
        self.threshold = threshold
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.threshold_val = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        G = self.num_groups
        eps = self.gn.eps
        out = torch.empty_like(x, dtype=torch.float32)

        cpg = C // G
        hwc = H * W
        group_elems = cpg * hwc
        BLOCK_SIZE = 1024
        if group_elems < BLOCK_SIZE:
            BLOCK_SIZE = triton.next_power_of_2(group_elems)

        grid = (N * G,)
        _group_norm_kernel[grid](
            x, self.gn.weight, self.gn.bias, out,
            N, C, H, W, G, self.threshold_val, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
