import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(X, Mean, Rstd, eps, C, hw, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = (b * C + c) * hw
    offs = tl.arange(0, BLOCK_SIZE)
    s = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    ss = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, hw, BLOCK_SIZE):
        idx = start + offs
        mask = idx < hw
        v = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        s += v
        ss += v * v
    n = hw.to(tl.float32)
    mean = tl.sum(s) / n
    var = tl.sum(ss) / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(Mean + b * C + c, mean)
    tl.store(Rstd + b * C + c, rstd)


@triton.jit
def _gn_cumprod_kernel(X, Mean, Rstd, Wgt, Bias, Out, C, hw,
                       BLOCK_HW: tl.constexpr, BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    hb = tl.program_id(2)
    offs = hb * BLOCK_HW + tl.arange(0, BLOCK_HW)
    mask = offs < hw
    acc = tl.full((BLOCK_HW,), 1.0, dtype=tl.float32)
    for cp in tl.static_range(BLOCK_C):
        cidx = tl.minimum(cp, C - 1)
        xv = tl.load(X + (b * C + cidx) * hw + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(Mean + b * C + cidx)
        r = tl.load(Rstd + b * C + cidx)
        wg = tl.load(Wgt + cidx)
        bs = tl.load(Bias + cidx)
        y = (xv - m) * r * wg + bs
        sel = (cp <= c) & (cp < C)
        ysel = tl.where(sel, y, 1.0)
        acc = acc * ysel
    tl.store(Out + (b * C + c) * hw + offs, acc.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(num_channels, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        hw = H * W
        out = torch.empty_like(x)

        Mean = torch.empty((B, C), device=x.device, dtype=torch.float32)
        Rstd = torch.empty((B, C), device=x.device, dtype=torch.float32)

        BLOCK_SIZE = min(triton.next_power_of_2(hw), 1024)
        _gn_stats_kernel[(B, C)](x, Mean, Rstd, self.eps, C, hw,
                                 BLOCK_SIZE=BLOCK_SIZE)

        BLOCK_HW = 128
        if hw < BLOCK_HW:
            BLOCK_HW = max(triton.next_power_of_2(hw), 1)
        n_hw_blocks = triton.cdiv(hw, BLOCK_HW)
        BLOCK_C = triton.next_power_of_2(C)
        _gn_cumprod_kernel[(B, C, n_hw_blocks)](
            x, Mean, Rstd, self.weight, self.bias, out, C, hw,
            BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C)

        return out
