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
    # grid = (N, num_groups): each program handles one (n, group)
    n = tl.program_id(0)
    g = tl.program_id(1)

    c_per_group = C // num_groups
    c_start = g * c_per_group
    group_len = c_per_group * HW

    base = x_ptr + n * C * HW
    c0 = c_start * HW

    # ---- first pass: mean and variance over the group ----
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, group_len, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < group_len
        v = tl.load(base + c0 + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)

    count = group_len
    mean = s / count
    var = sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- second pass: normalize and write ----
    for off in range(0, group_len, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < group_len
        v = tl.load(base + c0 + idx, mask=mask, other=0.0).to(tl.float32)
        c = (c0 + idx) // HW
        w = tl.load(weight_ptr + c, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(bias_ptr + c, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(out_ptr + n * C * HW + c0 + idx, y, mask=mask)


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

    def _gn(self, x, weight, bias):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        grid = (N, self.num_groups)
        BLOCK = 1024
        _groupnorm_kernel[grid](
            x, weight, bias, out,
            N, C, HW, self.num_groups,
            self.eps,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out

    def forward(self, x):
        x = self._gn(x, self.gn1_weight, self.gn1_bias)
        x = self._gn(x, self.gn2_weight, self.gn2_bias)
        return x
