import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(X, Mean, Rstd, C, HW, eps, BLOCK_HW: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = X + (pid_n * C + pid_c) * HW
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    x = tl.load(base + offs, mask=mask, other=0.0)
    mean = tl.sum(x, 0) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / HW
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(Mean + pid_n * C + pid_c, mean)
    tl.store(Rstd + pid_n * C + pid_c, rstd)


@triton.jit
def _gn_cumprod_kernel(X, OUT, Mean, Rstd, Wt, Bs, C, HW, BLOCK_HW: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    hw_start = pid_b * BLOCK_HW
    offs = tl.arange(0, BLOCK_HW)
    hw_offs = hw_start + offs
    mask = hw_offs < HW
    acc = tl.full((BLOCK_HW,), 1.0, dtype=X.dtype.element_ty)
    for c in range(C):
        base = X + (pid_n * C + c) * HW + hw_offs
        vals = tl.load(base, mask=mask, other=0.0)
        m = tl.load(Mean + pid_n * C + c)
        r = tl.load(Rstd + pid_n * C + c)
        w_c = tl.load(Wt + c)
        b_c = tl.load(Bs + c)
        y = (vals - m) * r * w_c + b_c
        acc = acc * y
        obase = OUT + (pid_n * C + c) * HW + hw_offs
        tl.store(obase, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        dev = x.device
        Mean = torch.empty((N, C), device=dev, dtype=x.dtype)
        Rstd = torch.empty((N, C), device=dev, dtype=x.dtype)
        OUT = torch.empty_like(x)

        BLOCK_HW = triton.next_power_of_2(HW)
        _gn_stats_kernel[(N, C)](x, Mean, Rstd, C, HW, self.eps, BLOCK_HW=BLOCK_HW)

        BHW = 128
        grid_b = triton.cdiv(HW, BHW)
        _gn_cumprod_kernel[(N, grid_b)](
            x, OUT, Mean, Rstd, self.weight, self.bias, C, HW,
            BLOCK_HW=BHW,
        )
        return OUT
