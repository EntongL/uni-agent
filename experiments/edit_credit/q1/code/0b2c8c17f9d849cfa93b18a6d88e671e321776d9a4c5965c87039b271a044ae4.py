import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    N, C, HW, num_groups,
    eps,
    BLOCK: tl.constexpr,
):
    # grid = (N * num_groups,)
    pid = tl.program_id(0)
    n = pid // num_groups
    g = pid % num_groups

    c_per_group = C // num_groups
    c_start = g * c_per_group
    c_end = c_start + c_per_group

    # ---- first pass: mean and variance over the group ----
    base = x_ptr + n * C * HW
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    count = 0
    for c in range(c_start, c_end):
        for h in range(0, HW, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < HW
            v = tl.load(base + (c * HW + offs), mask=mask, other=0.0).to(tl.float32)
            s += tl.sum(v)
            sq += tl.sum(v * v)
            count += tl.sum(mask.to(tl.float32))

    mean = s / count
    var = sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- second pass: normalize and write ----
    for c in range(c_start, c_end):
        w = tl.load(weight_ptr + c).to(tl.float32)
        b = tl.load(bias_ptr + c).to(tl.float32)
        for h in range(0, HW, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < HW
            v = tl.load(base + (c * HW + offs), mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * rstd * w + b
            tl.store(out_ptr + n * C * HW + (c * HW + offs), y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = 1e-5
        # Match reference parameter structure (two GroupNorm layers).
        self.gn1_weight = nn.Parameter(torch.ones(num_channels))
        self.gn1_bias = nn.Parameter(torch.zeros(num_channels))
        self.gn2_weight = nn.Parameter(torch.ones(num_channels))
        self.gn2_bias = nn.Parameter(torch.zeros(num_channels))

    def _apply(self, x, weight, bias):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        grid = (N * self.num_groups,)
        BLOCK = 256
        _groupnorm_kernel[grid](
            x, weight, bias, out,
            N, C, HW, self.num_groups,
            self.eps,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out

    def forward(self, x):
        x = self._apply(x, self.gn1_weight, self.gn1_bias)
        x = self._apply(x, self.gn2_weight, self.gn2_bias)
        return x
