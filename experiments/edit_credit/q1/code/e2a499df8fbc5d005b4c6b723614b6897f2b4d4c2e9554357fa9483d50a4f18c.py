import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# BatchNorm2d (training mode, running statistics) fused into one Triton kernel.
#
#   x has shape (N, C, H, W).  BatchNorm2d normalizes over (N, H, W) per
#   channel c:
#       mu_c = mean_{n,h,w} x[n,c,h,w]
#       var_c = biased_var_{n,h,w} x[n,c,h,w]
#       y[n,c,h,w] = (x[n,c,h,w] - mu_c) / sqrt(var_c + eps) * gamma_c + beta_c
#
# Each program owns one channel c and loops over the (N, H, W) elements with a
# flat index, accumulating sum and sum-of-squares in fp32.
# ---------------------------------------------------------------------------
@triton.jit
def _batchnorm2d_kernel(
    X, G, B, Y,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    HWp = HW + 1  # avoid division-by-zero when HW == 0

    s1 = 0.0
    s2 = 0.0
    for start in range(0, N * HW, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < N * HW
        n = i // HWp
        hw = i % HWp
        ptr = X + (n * C + c) * HW + hw
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        s1 += tl.sum(v, axis=0)
        s2 += tl.sum(v * v, axis=0)

    cnt = N * HW
    mu = s1 / cnt
    var = s2 / cnt - mu * mu
    rstd = 1.0 / tl.sqrt(var + eps)

    gamma = tl.load(G + c).to(tl.float32)
    beta = tl.load(B + c).to(tl.float32)

    for start in range(0, N * HW, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < N * HW
        n = i // HWp
        hw = i % HWp
        ptr = X + (n * C + c) * HW + hw
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        y = (v - mu) * rstd * gamma + beta
        tl.store(Y + (n * C + c) * HW + hw, y, mask=mask)


# ---------------------------------------------------------------------------
# GroupNorm fused into one Triton kernel.
#
#   x has shape (N, C, H, W).  Each program owns one (n, g) pair.  With
#   G = C / num_groups channels per group, group g covers channels
#   [g*G, (g+1)*G).  It normalizes over (G, H, W):
#       mu = mean, var = biased_var over those G*HW elements
#       y = (x - mu) / sqrt(var + eps) * gamma + beta
# ---------------------------------------------------------------------------
@triton.jit
def _groupnorm_kernel(
    X, G, B, Y,
    N, C, GPG, HW, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // C
    g = pid % C

    c0 = g * GPG
    c1 = c0 + GPG
    cnt = GPG * HW

    s1 = 0.0
    s2 = 0.0
    for start in range(0, cnt, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < cnt
        cc = c0 + i // HW
        hw = i % HW
        ptr = X + (n * C + cc) * HW + hw
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        s1 += tl.sum(v, axis=0)
        s2 += tl.sum(v * v, axis=0)

    mu = s1 / cnt
    var = s2 / cnt - mu * mu
    rstd = 1.0 / tl.sqrt(var + eps)

    gamma = tl.load(G + g).to(tl.float32)
    beta = tl.load(B + g).to(tl.float32)

    for start in range(0, cnt, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < cnt
        cc = c0 + i // HW
        hw = i % HW
        ptr = X + (n * C + cc) * HW + hw
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        y = (v - mu) * rstd * gamma + beta
        tl.store(Y + (n * C + cc) * HW + hw, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.num_groups = num_groups

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        bn = self.batchnorm
        eps = bn.eps

        # ---- BatchNorm2d (training mode, running stats) -------------------
        y1 = torch.empty_like(x)
        _batchnorm2d_kernel[(C,)](
            x, bn.weight, bn.bias, y1,
            N, C, HW, eps,
            BLOCK=1024,
        )

        # ---- GroupNorm -----------------------------------------------------
        G = C // self.num_groups
        y2 = torch.empty_like(y1)
        _groupnorm_kernel[(N * C,)](
            y1, bn.weight, bn.bias, y2,
            N, C, G, HW, eps,
            BLOCK=1024,
        )
        return y2
