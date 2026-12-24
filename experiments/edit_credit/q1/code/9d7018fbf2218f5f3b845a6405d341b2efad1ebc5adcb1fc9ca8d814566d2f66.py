import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gn_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    C,
    HW,
    G,
    eps,
    AFFINE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per (batch, channel). GroupNorm normalizes over the
    # channels belonging to the same group across the spatial dims.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    cpg = C // G
    g = c // cpg
    c0 = g * cpg

    # First pass: sum and sum-of-squares over the group's channels.
    acc_sum = tl.zeros([BLOCK], dtype=tl.float32)
    acc_sq = tl.zeros([BLOCK], dtype=tl.float32)
    for cc in range(c0, c0 + cpg):
        base = (b * C + cc) * HW
        for off in tl.range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < HW
            v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            v = tl.maximum(v, 0.0)
            acc_sum += v
            acc_sq += v * v

    total_sum = tl.sum(acc_sum)
    total_sq = tl.sum(acc_sq)
    n = HW * cpg
    mean = total_sum / n
    var = total_sq / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Second pass: normalize this channel.
    base = (b * C + c) * HW
    if AFFINE:
        w = tl.load(w_ptr + c).to(tl.float32)
        bias = tl.load(b_ptr + c).to(tl.float32)
    else:
        w = 1.0
        bias = 0.0
    for off in tl.range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        y = (v - mean) * rstd
        y = y * w + bias
        tl.store(out_ptr + base + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.in_channels = in_channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.group_norm = nn.GroupNorm(
            num_groups=num_groups,
            num_channels=num_channels,
            eps=eps,
            affine=affine,
        )

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        HW = H * W
        grid = (B * C,)
        _relu_gn_kernel[grid](
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            out,
            C,
            HW,
            self.num_groups,
            self.eps,
            AFFINE=self.affine,
            BLOCK=1024,
        )
        return out
