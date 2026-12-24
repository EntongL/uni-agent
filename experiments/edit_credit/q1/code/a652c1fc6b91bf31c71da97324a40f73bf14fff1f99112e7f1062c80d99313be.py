import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(X, mean, rstd, C, HW, eps, BS: tl.constexpr):
    c = tl.program_id(0)
    n = tl.program_id(1)
    # GroupNorm with num_groups == num_channels: each (n,c) is one group over
    # the H*W spatial block. Contiguous window [n*C*HW + c*HW, +HW).
    base = (n * C + c) * HW
    ssum = tl.zeros((), dtype=tl.float32)
    s2sum = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, HW, BS):
        o = start + tl.arange(0, BS)
        mk = o < HW
        v = tl.load(X + base + o, mask=mk, other=0.0).to(tl.float32)
        ssum += tl.sum(v)
        s2sum += tl.sum(v * v)
    m = ssum / HW
    var = tl.maximum(s2sum / HW - m * m, 0.0)
    rr = 1.0 / tl.sqrt(var + eps)
    tl.store(mean + n * C + c, m)
    tl.store(rstd + n * C + c, rr)


@triton.jit
def _gn_apply_kernel(X, Out, mean, rstd, Weight, Bias, C, HW,
                     BS: tl.constexpr, AFFINE: tl.constexpr):
    c = tl.program_id(0)
    n = tl.program_id(1)
    hi = n * C + c
    rowbase = hi * HW
    m = tl.load(mean + hi)
    rr = tl.load(rstd + hi)
    if AFFINE:
        wv = tl.load(Weight + c).to(tl.float32)
        bv = tl.load(Bias + c).to(tl.float32)
    for start in tl.range(0, HW, BS):
        hw = start + tl.arange(0, BS)
        mk = hw < HW
        v = tl.load(X + rowbase + hw, mask=mk, other=0.0).to(tl.float32)
        y = (v - m) * rr
        if AFFINE:
            y = y * wv + bv
        tl.store(Out + rowbase + hw, y, mask=mk)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_groups = num_features
        self.num_channels = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = self.eps
        dev = x.device
        x = x.contiguous()
        out = torch.empty_like(x)
        mean = torch.empty((N, C), device=dev, dtype=torch.float32)
        rstd = torch.empty((N, C), device=dev, dtype=torch.float32)
        _gn_stats_kernel[(C, N)](x, mean, rstd, C, HW, eps, BS=1024)
        _gn_apply_kernel[(C, N)](x, out, mean, rstd, self.weight, self.bias,
                                 C, HW, BS=1024, AFFINE=self.affine)
        return out
