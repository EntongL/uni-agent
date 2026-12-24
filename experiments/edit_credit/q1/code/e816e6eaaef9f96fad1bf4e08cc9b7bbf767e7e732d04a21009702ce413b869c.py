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
    pid = tl.program_id(0)
    n = C * HW
    # channel within group and group index
    c = pid % C
    g = c // (C // G)
    base = pid * HW
    # first pass: sum and sum of squares over the group
    _sum = tl.zeros([BLOCK], dtype=tl.float32)
    _sq = tl.zeros([BLOCK], dtype=tl.float32)
    for off in tl.range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        _sum += v
        _sq += v * v
    s = tl.sum(_sum)
    sq = tl.sum(_sq)
    mean = s / HW
    var = sq / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # second pass: normalize and write
    for off in tl.range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        y = (v - mean) * rstd
        w = tl.load(weight_ptr + c).to(tl.float32)
        b = tl.load(bias_ptr + c).to(tl.float32)
        y = y * w + b
        tl.store(out_ptr + base + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.in_channels = in_channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        HW = H * W
        grid = (C,)
        _relu_groupnorm_kernel[grid](
            x,
            self.weight,
            self.bias,
            out,
            C,
            HW,
            self.num_groups,
            self.eps,
            BLOCK=1024,
        )
        return out
