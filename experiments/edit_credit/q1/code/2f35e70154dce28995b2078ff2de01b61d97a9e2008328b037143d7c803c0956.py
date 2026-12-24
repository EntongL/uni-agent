import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_groupnorm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    C,
    HW,
    G,
    eps,
    BLOCK: tl.constexpr,
):
    # one program per (batch, channel); normalize over the group's channels
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    # group id and channels per group
    cpg = C // G
    g = c // cpg
    c0 = g * cpg

    # accumulate sum / sumsq over the group's channels
    _sum = tl.zeros([BLOCK], dtype=tl.float32)
    _sq = tl.zeros([BLOCK], dtype=tl.float32)
    for cc in range(c0, c0 + cpg):
        base = (b * C + cc) * HW
        for off in tl.range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < HW
            v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            v = tl.maximum(v, 0.0)
            _sum += v
            _sq += v * v
    s = tl.sum(_sum)
    sq = tl.sum(_sq)
    n = HW * cpg
    mean = s / n
    var = sq / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    base = (b * C + c) * HW
    w = tl.load(weight_ptr + c).to(tl.float32)
    bb = tl.load(bias_ptr + c).to(tl.float32)
    for off in tl.range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        y = (v - mean) * rstd
        y = y * w + bb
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
            num_groups=num_groups, num_channels=num_channels, eps=eps, affine=affine
        )

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        HW = H * W
        grid = (B * C,)
        _relu_groupnorm_kernel[grid](
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            out,
            C,
            HW,
            self.num_groups,
            self.eps,
            BLOCK=1024,
        )
        return out
