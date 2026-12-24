import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stat(X, nbase, c0, CPG, HW, total, eps, RB: tl.constexpr):
    ro = tl.arange(0, RB)
    a1 = 0.0
    a2 = 0.0
    for st in tl.range(0, total, RB):
        ii = st + ro
        mk = ii < total
        cl = ii // HW
        hwv = ii - (ii // HW) * HW
        ad = nbase + (c0 + cl).to(tl.int64) * HW + hwv
        vv = tl.load(X + ad, mask=mk, other=0.0).to(tl.float32)
        a1 += tl.sum(vv)
        a2 += tl.sum(vv * vv)
    nn = total.to(tl.float32)
    mean = a1 / nn
    var = tl.maximum(a2 / nn - mean * mean, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    return mean, rstd


@triton.jit
def _gn_cumprod_oneprog(
    X, Wt, Bs, Out,
    C, CPG, HW, eps,
    BH: tl.constexpr, RB: tl.constexpr,
):
    pid_n = tl.program_id(0)
    nbase = pid_n.to(tl.int64) * C * HW
    total = CPG * HW
    ho = tl.arange(0, BH)
    hm = ho < HW
    acc = tl.zeros((BH,), dtype=tl.float32) + 1.0
    for c in tl.range(0, C):
        g = c // CPG
        c0 = g * CPG
        mean, rstd = _stat(X, nbase, c0, CPG, HW, total, eps, RB)
        w = tl.load(Wt + c).to(tl.float32)
        b = tl.load(Bs + c).to(tl.float32)
        ad = nbase + c.to(tl.int64) * HW + ho
        xv = tl.load(X + ad, mask=hm, other=0.0).to(tl.float32)
        y = (xv - mean) * rstd * w + b
        acc = acc * y
        tl.store(Out + ad, acc.to(Out.dtype.element_ty), mask=hm)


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
        weight = self.group_norm.weight
        bias = self.group_norm.bias
        out = torch.empty_like(x)

        BH = max(16, triton.next_power_of_2(HW))
        RB = 128
        _gn_cumprod_oneprog[(B,)](
            x, weight, bias, out,
            C, CPG, HW, eps,
            BH=BH, RB=RB,
        )
        return out
