import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(X, Mean, Rstd,
                     C: tl.constexpr, G: tl.constexpr, HW, cpg: tl.constexpr,
                     eps, BLK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // G
    g = pid % G
    sumv = 0.0
    sumsq = 0.0
    cnt = 0.0
    c0 = g * cpg
    for ci in tl.static_range(cpg):
        c = c0 + ci
        base = X + (b * C + c).to(tl.int64) * HW
        for s0 in tl.range(0, HW, BLK):
            offs = s0 + tl.arange(0, BLK)
            msk = offs < HW
            v = tl.load(base + offs, mask=msk, other=0.0)
            vf = v.to(tl.float32)
            sumv += tl.sum(vf)
            sumsq += tl.sum(vf * vf)
            cnt += tl.sum(msk.to(tl.float32))
    mean = sumv / cnt
    var = sumsq / cnt - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(Mean + pid, mean)
    tl.store(Rstd + pid, rstd)


@triton.jit
def _gn_cumprod_apply_kernel(X, Mean, Rstd, Out,
                             C: tl.constexpr, G: tl.constexpr, HW, cpg: tl.constexpr,
                             BLK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    s0 = hb * BLK
    offs = s0 + tl.arange(0, BLK)
    msk = offs < HW
    acc = tl.full((BLK,), 1.0, tl.float32)
    for c in tl.static_range(C):
        g = c // cpg
        mg = b * G + g
        m = tl.load(Mean + mg)
        r = tl.load(Rstd + mg)
        base = (b * C + c) * HW
        xv = tl.load(X + base + offs, mask=msk, other=0.0).to(tl.float32)
        val = (xv - m) * r
        acc = acc * val
        tl.store(Out + base + offs, acc, mask=msk)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = int(num_channels)
        self.num_groups = int(num_groups)
        self.eps = float(eps)
        self.cpg = self.num_channels // self.num_groups

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        G = self.num_groups
        cpg = self.cpg
        dev = x.device
        odt = x.dtype
        mean = torch.empty((B * G,), device=dev, dtype=torch.float32)
        rstd = torch.empty((B * G,), device=dev, dtype=torch.float32)
        out = torch.empty((B, C, H, W), device=dev, dtype=odt)

        SBLK = 128
        _gn_stats_kernel[(B * G,)](x, mean, rstd,
                                   C=C, G=G, HW=HW, cpg=cpg,
                                   eps=self.eps, BLK=SBLK)
        ABLK = 128
        nhbt = triton.cdiv(HW, ABLK)
        _gn_cumprod_apply_kernel[(B, nhbt)](x, mean, rstd, out,
                                            C=C, G=G, HW=HW, cpg=cpg,
                                            BLK=ABLK)
        return out


def get_inputs():
    batch_size = 128
    num_channels = 3
    height, width = 32, 32
    x = torch.randn(batch_size, num_channels, height, width)
    return [x]


def get_init_inputs():
    num_channels = 3
    num_groups = 3
    eps = 1e-5
    return [num_channels, num_groups, eps]
