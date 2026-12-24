import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_rem_kernel(
    X,        # [N, C, S] contiguous input
    OUT,      # [N, C, S] output
    GAMMA,    # [C]
    BETA,     # [C]
    C, S, CPG, eps,
    BLK_S: tl.constexpr,
    BLK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // CPG
    g = pid % CPG
    g0 = g * CPG
    g1 = g0 + CPG
    base_n = n * C * S
    inv_s = 1.0 / S

    # ---- Pass A: deterministic mean / sum-of-squares over the whole group. ----
    m0 = tl.zeros((BLK_C,), tl.float32)
    s0 = tl.zeros((BLK_C,), tl.float32)
    for c0 in range(g0, g1, BLK_C):
        c0c = c0 + tl.arange(0, BLK_C)
        cm = c0c < g1
        s = tl.arange(0, BLK_S)
        mask = cm[:, None] & (s < S)[None, :]
        ptr = X + base_n + (c0c[:, None] * S + s[None, :])
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        m0 += tl.sum(x, axis=1)
        s0 += tl.sum(x * x, axis=1)

    mean = m0 * inv_s
    var = s0 * inv_s - mean * mean
    rstd = 1.0 / tl.sqrt(tl.maximum(var, 0.0) + eps)

    # ---- Pass B: normalize, affine, remainder(x, 2.0). ----
    for c0 in range(g0, g1, BLK_C):
        c0c = c0 + tl.arange(0, BLK_C)
        cm = c0c < g1
        s = tl.arange(0, BLK_S)
        mask = cm[:, None] & (s < S)[None, :]
        ptr = X + base_n + (c0c[:, None] * S + s[None, :])
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)

        xn = (x - mean[:, None]) * rstd[:, None]
        gam = tl.load(GAMMA + c0c, mask=cm, other=0.0).to(tl.float32)
        bet = tl.load(BETA + c0c, mask=cm, other=0.0).to(tl.float32)
        y = xn * gam[:, None] + bet[:, None]

        # torch.remainder(y, 2.0) == y - 2.0 * floor(y / 2.0), exact for |y| < 2**23.
        q = y - 2.0 * tl.floor(y * 0.5)

        optr = OUT + base_n + (c0c[:, None] * S + s[None, :])
        tl.store(optr, q.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.register_buffer("gn_gamma", torch.ones(num_channels))
        self.register_buffer("gn_beta", torch.zeros(num_channels))
        self._cp = num_channels
        self._gp = num_groups

    def forward(self, x):
        N, C, H, W = x.shape
        CPG = self._cp // self._gp
        S = H * W
        out = torch.empty_like(x)
        _gn_rem_kernel[(N * CPG,)](
            x, out, self.gn_gamma, self.gn_beta,
            C, S, CPG, 1e-5,
            BLK_S=triton.next_power_of_2(S),
            BLK_C=triton.next_power_of_2(min(CPG, 64)),
        )
        return out
