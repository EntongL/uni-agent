import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_cumprod_fused(
    X, Wt, Bs, Out,
    C, CPG, HW, G, eps,
    BLOCK_HW: tl.constexpr, RB: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_hwb = tl.program_id(1)
    nbase = pid_n.to(tl.int64) * C * HW
    hoffs = pid_hwb * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hmask = hoffs < HW
    ro = tl.arange(0, RB)
    acc = tl.zeros((BLOCK_HW,), dtype=tl.float32) + 1.0
    total = CPG * HW
    for c in tl.range(0, C):
        g = c // CPG
        c0 = g * CPG
        s1 = 0.0
        s2 = 0.0
        for st in tl.range(0, total, RB):
            ii = st + ro
            mk = ii < total
            cl = ii // HW
            hwv = ii - (ii // HW) * HW
            ad = nbase + (c0 + cl).to(tl.int64) * HW + hwv
            vv = tl.load(X + ad, mask=mk, other=0.0).to(tl.float32)
            s1 += tl.sum(vv)
            s2 += tl.sum(vv * vv)
        nn = total.to(tl.float32)
        mean = s1 / nn
        var = s2 / nn - mean * mean
        var = tl.maximum(var, 0.0)
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(Wt + c).to(tl.float32)
        b = tl.load(Bs + c).to(tl.float32)
        ad2 = nbase + c.to(tl.int64) * HW + hoffs
        xv = tl.load(X + ad2, mask=hmask, other=0.0).to(tl.float32)
        y = (xv - mean) * rstd * w + b
        acc = acc * y
        tl.store(Out + ad2, acc.to(Out.dtype.element_ty), mask=hmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=eps)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, Wd = x.shape
        HW = H * Wd
        G = self.num_groups
        CPG = C // G
        eps = self.eps
        dev = x.device
        weight = self.group_norm.weight
        bias = self.group_norm.bias
        out = torch.empty_like(x)

        BLOCK_HW = 128
        RB = 128
        n_hwb = triton.cdiv(HW, BLOCK_HW)
        _gn_cumprod_fused[(B, n_hwb)](
            x, weight, bias, out,
            C, CPG, HW, G, eps,
            BLOCK_HW=BLOCK_HW, RB=RB,
        )
        return out
