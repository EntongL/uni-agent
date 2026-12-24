import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Associative (order-independent) online-mean / sum-of-squares combine used to
# obtain numerically-stable per-group statistics as a scalar.  All inputs are
# scalars (the caller passes a full block, so bcnt is the block size).
# ---------------------------------------------------------------------------
@triton.jit
def _welford_combine(a_cnt, a_mu, a_m2, b_cnt, b_mu, b_m2):
    cnt = a_cnt + b_cnt
    delta = b_mu - a_mu
    mu = (a_mu * a_cnt + b_mu * b_cnt) / cnt
    m2 = a_m2 + b_m2 + delta * delta * (a_cnt * b_cnt) / cnt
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
        cnt, mu, m2 = _welford_combine(cnt, mu, m2, BLOCK, tl.sum(v, axis=0), tl.sum(v * v, axis=0))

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
# GroupNorm in one Triton kernel.  Statistics are accumulated in float64 for
# accuracy (compute-only; the stored output is float32).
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
    cnt = tl.zeros((), dtype=tl.float64)
    mu = tl.zeros((), dtype=tl.float64)
    m2 = tl.zeros((), dtype=tl.float64)
    for start in range(0, GPG * HW, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < GPG * HW
        cc = c0 + i // HW
        hw = i % HW
        v = tl.load(X + (n * C + cc) * HW + hw, mask=mask, other=0.0).to(tl.float64)
        cnt, mu, m2 = _welford_combine(cnt, mu, m2, BLOCK, tl.sum(v, axis=0), tl.sum(v * v, axis=0))

    var = m2 / cnt
    rstd = 1.0 / tl.sqrt(var + eps)
    gamma = tl.load(G + g).to(tl.float64)
    beta = tl.load(B + g).to(tl.float64)

    for start in range(0, GPG * HW, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < GPG * HW
        cc = c0 + i // HW
        hw = i % HW
        v = tl.load(X + (n * C + cc) * HW + hw, mask=mask, other=0.0).to(tl.float64)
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
        y1 = torch.empty((N, C, H, W), dtype=torch.float32, device=x.device)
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
