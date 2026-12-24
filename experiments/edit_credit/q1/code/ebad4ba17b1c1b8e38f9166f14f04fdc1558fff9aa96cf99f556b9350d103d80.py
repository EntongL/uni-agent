import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(xp, wptr, bptr, outp, L, eps, AFFINE: tl.constexpr,
                   NSUB: tl.constexpr, SUB: tl.constexpr):
    pid = tl.program_id(0)
    nsub = tl.num_programs(0)
    start = pid * SUB
    off = tl.arange(0, SUB)
    mask = (start + off) < L
    xp_ = xp + start + off
    outp_ = outp + start + off

    x = tl.load(xp_, mask=mask, other=0.0).to(tl.float32)
    msum = tl.sum(x)
    qsum = tl.sum(x * x)
    for k in tl.range(1, NSUB):
        kstart = (pid + k * nsub) * SUB
        kmask = (kstart + off) < L
        kk = tl.load(xp + kstart + off, mask=kmask, other=0.0).to(tl.float32)
        msum += tl.sum(kk)
        qsum += tl.sum(kk * kk)

    mean = msum / L
    var = qsum / L - mean * mean
    rstd = tl.rsqrt(var + eps)
    if AFFINE:
        wg = tl.load(wptr + pid)
        bg = tl.load(bptr + pid)
    else:
        wg = 1.0
        bg = 0.0

    y = (x - mean) * rstd
    if AFFINE:
        y = y * wg + bg
    tl.store(outp_, y.to(xp.dtype), mask=mask)
    for k in tl.range(1, NSUB):
        kstart = (pid + k * nsub) * SUB
        kmask = (kstart + off) < L
        kk = tl.load(xp + kstart + off, mask=kmask, other=0.0).to(tl.float32)
        yy = (kk - mean) * rstd
        if AFFINE:
            yy = yy * wg + bg
        tl.store(outp + kstart + off, yy.to(xp.dtype), mask=kmask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.register_parameter("weight", nn.Parameter(torch.ones(num_features)))
        self.register_parameter("bias", nn.Parameter(torch.zeros(num_features)))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        L = H * W
        out = torch.empty_like(x)
        SUB = 1024
        NSUB = (L + SUB - 1) // SUB
        _gn_fwd_kernel[(NSUB * C,)](
            x, self.weight, self.bias, out, L, self.eps,
            AFFINE=self.affine, NSUB=NSUB, SUB=SUB,
        )
        return out
