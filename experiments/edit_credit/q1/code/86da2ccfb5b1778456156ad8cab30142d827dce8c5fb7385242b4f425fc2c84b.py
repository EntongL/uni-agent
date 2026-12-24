import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(xf, wptr, bptr, of, C, L, eps, AFFINE: tl.constexpr,
                   NSUB: tl.constexpr, SUB: tl.constexpr):
    pid = tl.program_id(0)
    nsub = tl.num_programs(0)
    g0 = pid * L
    off = tl.arange(0, SUB)

    msum = tl.zeros((SUB,), tl.float32)
    qsum = tl.zeros((SUB,), tl.float32)
    for i in tl.range(NSUB):
        idx = i * SUB + off
        x = tl.load(xf + g0 + idx).to(tl.float32)
        msum += x
        qsum += x * x

    mean = tl.sum(msum) / L
    var = tl.sum(qsum) / L - mean * mean
    rstd = tl.rsqrt(var + eps)
    if AFFINE:
        wg = tl.load(wptr + pid)
        bg = tl.load(bptr + pid)
    else:
        wg = 1.0
        bg = 0.0

    for i in tl.range(NSUB):
        idx = i * SUB + off
        x = tl.load(xf + g0 + idx).to(tl.float32)
        y = (x - mean) * rstd
        if AFFINE:
            y = y * wg + bg
        tl.store(of + g0 + idx, y)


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
        xflat = x.view(-1)
        C = self.num_features
        L = xflat.numel() // C
        out = torch.empty_like(x)
        oflat = out.view(-1)
        SUB = 1024
        NSUB = (L + SUB - 1) // SUB
        _gn_fwd_kernel[(C,)](
            xflat, self.weight, self.bias, oflat, C, L, self.eps,
            AFFINE=self.affine, NSUB=NSUB, SUB=SUB,
        )
        return out
