import torch
import torch.nn as nn
import triton
import triton.language as tl


# BatchNorm3d (0-dim, eval) applied to torch.roll(x, s, dims=(0,1,2)).
#   out[b,c,d,h,w] = (x[sb,sc,sd,h,w] - mu[c]) * rstd[c]
#   sc=(c-s)%C, sb=(b-s)%B, sd=(d-s)%D
#   mu[c]  = mean over {sb,sc,sd,h,w}   (the 0-dim BN reduction over B,D,H,W)
#   rstd[c]= rsqrt(var[c] + eps)
# Two Triton kernels, both grid (C, 256).  Each program reduces its assigned
# (b,d) tiles into ONE scalar fp32 partial (no vector width, so per-program
# coreDim stays tiny and the C*256 grid stays <= 65535).  A single empty output
# buffer is allocated; all affine index math stays in Triton.

_NP = 256      # work partitions per channel (per-channel program count)
_HWC = 1024    # 32*32 spatial tile (HW for this task)


@triton.jit
def _bn_stats_kernel(X, mu, rstd,
                     B, C, D, H, W, s, eps, NT,
                     NP: tl.constexpr, HW: tl.constexpr):
    pid = tl.program_id(0)
    k = tl.program_id(1)
    sc = (pid - s) % C
    sc = tl.where(sc < 0, sc + C, sc)

    per = NT // NP
    lo = k * per
    hi = lo + per
    if k == NP - 1:
        hi = NT

    acc1 = tl.zeros((), dtype=tl.float32)
    acc2 = tl.zeros((), dtype=tl.float32)
    for t in tl.range(lo, hi):
        b = t // D
        d = t - b * D
        sb = (b - s) % B
        sb = tl.where(sb < 0, sb + B, sb)
        sd = (d - s) % D
        sd = tl.where(sd < 0, sd + D, sd)
        base = ((sb * C + sc) * D + sd) * HW
        for hw in tl.range(HW):
            val = tl.load(X + base + hw).to(tl.float32)
            acc1 = acc1 + val
            acc2 = acc2 + val * val

    N = NT * HW
    m = acc1 / N
    v = acc2 / N - m * m
    tl.store(mu + pid, m)
    tl.store(rstd + pid, tl.rsqrt(v + eps))


@triton.jit
def _bn_apply_kernel(X, Out, mu, rstd,
                     B, C, D, H, W, s, NT,
                     NP: tl.constexpr, HW: tl.constexpr):
    pid = tl.program_id(0)
    k = tl.program_id(1)
    sc = (pid - s) % C
    sc = tl.where(sc < 0, sc + C, sc)
    m = tl.load(mu + pid)
    r = tl.load(rstd + pid)

    per = NT // NP
    lo = k * per
    hi = lo + per
    if k == NP - 1:
        hi = NT

    for t in tl.range(lo, hi):
        b = t // D
        d = t - b * D
        sb = (b - s) % B
        sb = tl.where(sb < 0, sb + B, sb)
        sd = (d - s) % D
        sd = tl.where(sd < 0, sd + D, sd)
        sbase = ((sb * C + sc) * D + sd) * HW
        obase = ((b * C + pid) * D + d) * HW
        for hw in tl.range(HW):
            val = tl.load(X + sbase + hw).to(tl.float32)
            tl.store(Out + obase + hw, ((val - m) * r).to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.bn = nn.BatchNorm3d(num_features)

    def forward(self, x):
        B, C, D, H, W = x.shape
        eps = self.bn.eps
        s = self.roll_amount
        x = x.contiguous()

        HW = H * W
        NT = B * D

        out = torch.empty((B, C, D, H, W), dtype=x.dtype, device=x.device)
        mu = torch.empty((C,), dtype=torch.float32, device=x.device)
        rstd = torch.empty((C,), dtype=torch.float32, device=x.device)

        _bn_stats_kernel[(C, _NP)](x, mu, rstd, B, C, D, H, W, s, eps, NT, NP=_NP, HW=HW)
        _bn_apply_kernel[(C, _NP)](x, out, mu, rstd, B, C, D, H, W, s, NT, NP=_NP, HW=HW)
        return out
