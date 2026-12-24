import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# BatchNorm2d (training mode, running statistics) in one Triton kernel.
#   x has shape (N, C, H, W); normalize over (N, H, W) per channel c:
#       y = (x - mu_c) / sqrt(var_c + eps) * gamma_c + beta_c
#   mu_c  = mean over (N, H, W);  var_c = biased variance.
# Each program owns one channel c and loops over the (N, H, W) elements.
# The output dtype mirrors torch's running-stat (float64) BatchNorm output.
# ---------------------------------------------------------------------------
@triton.jit
def _batchnorm2d_kernel(
    X, G, B, Y,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    total = N * HW

    cnt = 0.0
    s1 = 0.0
    s2 = 0.0
    for start in range(0, total, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < total
        n = i // HW
        hw = i % HW
        v = tl.load(X + (n * C + c) * HW + hw, mask=mask, other=0.0).to(tl.float32)
        cnt += tl.sum(mask.to(tl.float32), axis=0)
        s1 += tl.sum(v, axis=0)
        s2 += tl.sum(v * v, axis=0)

    mu = s1 / cnt
    var = s2 / cnt - mu * mu
    rstd = 1.0 / tl.sqrt(var + eps)
    gamma = tl.load(G + c).to(tl.float32)
    beta = tl.load(B + c).to(tl.float32)

    for start in range(0, total, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < total
        n = i // HW
        hw = i % HW
        v = tl.load(X + (n * C + c) * HW + hw, mask=mask, other=0.0).to(tl.float32)
        y = (v - mu) * rstd * gamma + beta
        tl.store(Y + (n * C + c) * HW + hw, y, mask=mask)


# ---------------------------------------------------------------------------
# GroupNorm (no affine) in one Triton kernel.
#   x has shape (N, C, H, W).  Each program owns one (n, g) pair; group g
#   covers channels [g*GPG, (g+1)*GPG).  Normalize over (GPG, H, W):
#       y = (x - mu) / sqrt(var + eps)
# ---------------------------------------------------------------------------
@triton.jit
def _groupnorm_kernel(
    X, Y,
    N, C, GPG, HW, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // C
    g = pid % C
    c0 = g * GPG
    total = GPG * HW

    cnt = 0.0
    s1 = 0.0
    s2 = 0.0
    for start in range(0, total, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < total
        cc = c0 + i // HW
        hw = i % HW
        v = tl.load(X + (n * C + cc) * HW + hw, mask=mask, other=0.0).to(tl.float32)
        cnt += tl.sum(mask.to(tl.float32), axis=0)
        s1 += tl.sum(v, axis=0)
        s2 += tl.sum(v * v, axis=0)

    mu = s1 / cnt
    var = s2 / cnt - mu * mu
    rstd = 1.0 / tl.sqrt(var + eps)

    for start in range(0, total, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < total
        cc = c0 + i // HW
        hw = i % HW
        v = tl.load(X + (n * C + cc) * HW + hw, mask=mask, other=0.0).to(tl.float32)
        y = (v - mu) * rstd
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
        G = C // self.num_groups

        # ---- BatchNorm2d (training mode, running stats -> float64) --------
        y1 = torch.empty((N, C, H, W), dtype=torch.float64, device=x.device)
        _batchnorm2d_kernel[(C,)](
            x, bn.weight, bn.bias, y1,
            N, C, HW, eps,
            BLOCK=1024,
        )

        # ---- GroupNorm (no affine) ----------------------------------------
        y2 = torch.empty((N, C, H, W), dtype=torch.float64, device=x.device)
        _groupnorm_kernel[(N * C,)](
            y1, y2,
            N, C, G, HW, eps,
            BLOCK=1024,
        )
        return y2
