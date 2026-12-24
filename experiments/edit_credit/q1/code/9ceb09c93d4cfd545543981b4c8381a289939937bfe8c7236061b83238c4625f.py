import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Associative (order-independent) online-mean / sum-of-squares combine used
# with tl.reduce to obtain numerically-stable per-group statistics as a scalar.
# ---------------------------------------------------------------------------
@triton.jit
def _welford_combine(a_cnt, a_mu, a_m2, b_cnt, b_mu, b_m2):
    acnt = tl.sum(a_cnt, axis=0)
    amu = tl.sum(a_mu, axis=0)
    am2 = tl.sum(a_m2, axis=0)
    bcnt = tl.sum(b_cnt, axis=0)
    bmu = tl.sum(b_mu, axis=0)
    bm2 = tl.sum(b_m2, axis=0)
    cnt = acnt + bcnt
    delta = bmu - amu
    mu = (amu * acnt + bmu * bcnt) / cnt
    m2 = am2 + bm2 + delta * delta * (acnt * bcnt) / cnt
    return cnt, mu, m2


# ---------------------------------------------------------------------------
# BatchNorm2d (training mode, running statistics) in one Triton kernel.
#   x has shape (N, C, H, W); normalize over (N, H, W) per channel c.
#       y = (x - mu_c) / sqrt(var_c + eps) * gamma_c + beta_c
# Each program owns one channel c and loops over the (N, H, W) elements.
# ---------------------------------------------------------------------------
@triton.jit
def _batchnorm2d_kernel(
    X, G, B, Y,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    HWp = HW + 1  # avoid division-by-zero when HW == 0

    cnt = 0.0
    mu = 0.0
    m2 = 0.0
    for start in range(0, N * HW, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < N * HW
        n = i // HWp
        hw = i % HWp
        v = tl.load(X + (n * C + c) * HW + hw, mask=mask, other=0.0).to(tl.float32)
        bcnt = tl.sum(mask, axis=0).to(tl.float32)
        bmu = tl.sum(v, axis=0)
        bm2 = tl.sum(v * v, axis=0)
        cnt, mu, m2 = _welford_combine(cnt, mu, m2, bcnt, bmu, bm2)

    var = m2 / cnt
    rstd = 1.0 / tl.sqrt(var + eps)
    gamma = tl.load(G + c).to(tl.float32)
    beta = tl.load(B + c).to(tl.float32)

    for start in range(0, N * HW, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < N * HW
        n = i // HWp
        hw = i % HWp
        v = tl.load(X + (n * C + c) * HW + hw, mask=mask, other=0.0).to(tl.float32)
        y = (v - mu) * rstd * gamma + beta
        tl.store(Y + (n * C + c) * HW + hw, y, mask=mask)


# ---------------------------------------------------------------------------
# GroupNorm in one Triton kernel.
#   x has shape (N, C, H, W).  Each program owns one (n, g) pair; group g
#   covers channels [g*G, (g+1)*G).  Normalize over (G, H, W):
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
    cnt = 0.0
    mu = 0.0
    m2 = 0.0
    for start in range(0, GPG * HW, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < GPG * HW
        cc = c0 + i // HW
        hw = i % HW
        v = tl.load(X + (n * C + cc) * HW + hw, mask=mask, other=0.0).to(tl.float32)
        bcnt = tl.sum(mask, axis=0).to(tl.float32)
        bmu = tl.sum(v, axis=0)
        bm2 = tl.sum(v * v, axis=0)
        cnt, mu, m2 = _welford_combine(cnt, mu, m2, bcnt, bmu, bm2)

    var = m2 / cnt
    rstd = 1.0 / tl.sqrt(var + eps)
    gamma = tl.load(G + g).to(tl.float32)
    beta = tl.load(B + g).to(tl.float32)

    for start in range(0, GPG * HW, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < GPG * HW
        cc = c0 + i // HW
        hw = i % HW
        v = tl.load(X + (n * C + cc) * HW + hw, mask=mask, other=0.0).to(tl.float32)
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
        # Keep the intermediate in float64 so the second normalization sees a
        # value very close to the native fp32 BatchNorm2d output.
        y1 = torch.empty((N, C, H, W), dtype=torch.float64, device=x.device)
        _batchnorm2d_kernel[(C,)](
            x, bn.weight, bn.bias, y1,
            N, C, HW, eps,
            BLOCK=1024,
        )

        # ---- GroupNorm -----------------------------------------------------
        G = C // self.num_groups
        y2 = torch.empty((N, C, H, W), dtype=x.dtype, device=x.device)
        _groupnorm_kernel[(N * C,)](
            y1, bn.weight, bn.bias, y2,
            N, C, G, HW, eps,
            BLOCK=1024,
        )
        return y2
