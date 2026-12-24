import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fused_kernel(
    X,          # [N, C, H, W]
    W,          # [C]  group_norm weight (gamma)
    B,          # [C]  group_norm bias  (beta)
    OUT,        # [N, C, H, W]
    C, H, W, G,
    eps,
    S,          # H*W  spatial size per channel
    CPG,        # channels per group
    BLK_S: tl.constexpr,
    BLK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    N = tl.cdiv(C, CPG)  # batch (N) index
    GID = pid // N
    n = pid % N

    g0 = GID * CPG
    g1 = g0 + CPG
    gmid = (g0 + g1) // 2

    # ---- Pass A: accumulate mean / variance with a running sum-of-squares. ----
    mean = tl.zeros((BLK_C,), tl.float32)
    sq = tl.zeros((BLK_C,), tl.float32)
    cnt = tl.zeros((BLK_C,), tl.float32)

    c0 = g0
    while c0 < g1:
        c0c = c0 + tl.arange(0, BLK_C)
        cmask = c0c < g1
        s = tl.arange(0, BLK_S)
        smask = s < S
        mask = cmask[:, None] & smask[None, :]
        ptr = X + ((n * C + c0c[:, None]) * S + s[None, :])
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        mean += tl.sum(x, axis=1)
        sq += tl.sum(x * x, axis=1)
        cnt += tl.sum(tl.where(mask, 1.0, 0.0), axis=1)
        c0 += BLK_C

    inv_s = 1.0 / S
    mean = mean * inv_s
    var = sq * inv_s - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- Pass B: normalize, affine, remainder(x, 2.0). ----
    c0 = g0
    while c0 < g1:
        c0c = c0 + tl.arange(0, BLK_C)
        cmask = c0c < g1
        s = tl.arange(0, BLK_S)
        smask = s < S
        mask = cmask[:, None] & smask[None, :]
        ptr = X + ((n * C + c0c[:, None]) * S + s[None, :])
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)

        xn = (x - mean[:, None]) * rstd[:, None]
        gamma = tl.load(W + c0c, mask=cmask, other=0.0).to(tl.float32)
        beta = tl.load(B + c0c, mask=cmask, other=0.0).to(tl.float32)
        y = xn * gamma[:, None] + beta[:, None]

        # torch.remainder(x, 2.0) = x - 2.0 * floor(x / 2.0)
        q = y - 2.0 * tl.floor(y * 0.5)
        q = tl.where(q >= 2.0, q - 2.0, q)

        optr = OUT + ((n * C + c0c[:, None]) * S + s[None, :])
        tl.store(optr, q.to(OUT.dtype.element_ty), mask=mask)
        c0 += BLK_C


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)

    def forward(self, x):
        N, C, H, W = x.shape
        G = self.group_norm.num_groups
        S = H * W
        CPG = C // G
        eps = self.group_norm.eps

        out = torch.empty_like(x)

        grid = (N * G,)
        _gn_fused_kernel[grid](
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            out,
            C, H, W, G,
            eps,
            S,
            CPG,
            BLK_S=triton.next_power_of_2(S),
            BLK_C=triton.next_power_of_2(min(CPG, 64)),
        )
        return out
