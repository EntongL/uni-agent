import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    X, Y, W, B,
    C, G, HW,
    eps,
    BLOCK: tl.constexpr,
):
    # 2D grid: (N, G).  Each program normalizes one (batch, group).
    n = tl.program_id(0)
    g = tl.program_id(1)

    c0 = g * C // G
    c1 = c0 + C // G

    # base offset to the start of this (batch, group) block: n * (C*HW) + c0 * HW
    base = n * (C * HW) + c0 * HW

    # ---- pass 1: mean and variance over all (c, hw) in the group ----
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(c0, c1):
        for hw0 in range(0, HW, BLOCK):
            hw = hw0 + tl.arange(0, BLOCK)
            mask = hw < HW
            ptr = X + base + (c - c0) * HW + hw
            v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
            total += v
            total_sq += v * v

    count = (C // G) * HW
    mean = tl.sum(total) / count
    var = tl.sum(total_sq) / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- pass 2: normalize and write ----
    for c in range(c0, c1):
        w = tl.load(W + c).to(tl.float32)
        b = tl.load(B + c).to(tl.float32)
        for hw0 in range(0, HW, BLOCK):
            hw = hw0 + tl.arange(0, BLOCK)
            mask = hw < HW
            ptr = base + (c - c0) * HW + hw
            v = tl.load(X + ptr, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * rstd * w + b
            tl.store(Y + ptr, y.to(Y.dtype.element_ty), mask=mask)


def _groupnorm(x, weight, bias, num_groups, eps):
    N, C, H, W = x.shape
    HW = H * W
    x2d = x.view(N, C * HW)
    y2d = torch.empty_like(x2d)
    grid = (N, num_groups)
    _groupnorm_kernel[grid](
        x2d, y2d, weight, bias,
        C, num_groups, HW,
        eps,
        BLOCK=1024,
        num_warps=4,
    )
    return y2d.view(N, C, H, W)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = 1e-5
        self.weight1 = nn.Parameter(torch.ones(num_channels))
        self.bias1 = nn.Parameter(torch.zeros(num_channels))
        self.weight2 = nn.Parameter(torch.ones(num_channels))
        self.bias2 = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = _groupnorm(x, self.weight1, self.bias1, self.num_groups, self.eps)
        x = _groupnorm(x, self.weight2, self.bias2, self.num_groups, self.eps)
        return x
