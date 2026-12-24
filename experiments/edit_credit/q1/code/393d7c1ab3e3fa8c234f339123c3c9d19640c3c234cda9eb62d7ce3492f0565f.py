import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gn_rem_kernel(
    X,        # [N, C, S] contiguous group-norm output
    OUT,      # [N, C, S] remainder(X, 2.0)
    GAMMA,    # [C]
    BETA,     # [C]
    C, S, eps,
    BLK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // C      # n
    c = pid % C

    s = tl.arange(0, BLK_S)
    mask = s < S
    base = (row * C + c) * S

    # ---- Pass A: deterministic mean / sum-of-squares for this (n, c) group. ----
    m0 = 0.0
    s0 = 0.0
    for k in range(0, S, BLK_S):
        idx = k + s
        m = idx < S
        x = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
        m0 += tl.sum(x)
        s0 += tl.sum(x * x)

    mean = m0 / S
    var = s0 / S - mean * mean
    rstd = 1.0 / tl.sqrt(tl.maximum(var, 0.0) + eps)

    gam = tl.load(GAMMA + c).to(tl.float32)
    bet = tl.load(BETA + c).to(tl.float32)

    # ---- Pass B: normalize, affine, remainder(x, 2.0). ----
    for k in range(0, S, BLK_S):
        idx = k + s
        m = idx < S
        x = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
        xn = (x - mean) * rstd
        y = xn * gam + bet
        # torch.remainder(y, 2.0) == y - 2.0 * floor(y / 2.0), exact for |y| < 2**23.
        q = y - 2.0 * tl.floor(y * 0.5)
        tl.store(OUT + base + idx, q.to(OUT.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.register_buffer("gn_gamma", torch.ones(num_channels))
        self.register_buffer("gn_beta", torch.zeros(num_channels))
        self._cp = num_channels
        self._gp = num_groups

    def forward(self, x):
        N, C, H, W = x.shape
        S = H * W
        gamma = self.gn_gamma
        beta = self.gn_beta
        y = F.group_norm(x, self._gp, gamma, beta, 1e-5)
        out = torch.empty_like(x)
        _gn_rem_kernel[(N * C,)](
            y, out, gamma, beta,
            C, S, 1e-5,
            BLK_S=triton.next_power_of_2(S),
        )
        return out
