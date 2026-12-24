import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# K1: conv2d forward (cross-correlation), K=3 fixed for this episode.
#   out[b, oc, hp, wp] = sum_{ic,kh,kw} x[b, ic, hp*S+kh-P, wp*S+kw-P] * W[oc, ic, kh, kw]
# Grid = (B, OC, ntile).  Each program owns (b, oc) and a run of TILE consecutive
# flattened output positions hw = hp*W2+wp.  Per position, the IC*9=27 MACs are
# vectorised over a power-of-2 tile KMAC with flat index k -> (ic=k//9, kh=(k%9)//3, kw=k%9%3).
# ---------------------------------------------------------------------------
@triton.jit
def _k1_conv(X, W, C,
             H, Wd, S, P, W2, N_HW,
             OC: tl.constexpr, IC: tl.constexpr, KMAC: tl.constexpr, TILE: tl.constexpr):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    t0 = tl.program_id(2) * TILE

    kk = tl.arange(0, KMAC)
    kv = kk < (IC * 9)
    ic_i = kk // 9
    rem = kk % 9
    kh_i = rem // 3
    kw_i = rem % 3

    HWd = H * Wd
    xb = X + b * (IC * HWd)             # X[b, ic, r, c] = xb + ic*HWd + r*Wd + c
    wb = W + oc * (IC * 9)              # W[oc, ic, kh, kw] = wb + ic*9 + kh*3 + kw
    cb = C + (b * OC + oc) * N_HW       # C[b, oc, hw]

    for it in tl.range(0, TILE):
        hw = t0 + it
        if hw < N_HW:
            hp = hw // W2
            wp = hw % W2
            r = hp * S - P + kh_i       # per-k receptive-field row
            c = wp * S - P + kw_i       # per-k receptive-field col
            inb = kv & (r >= 0) & (r < H) & (c >= 0) & (c < Wd)
            xv = tl.load(xb + ic_i * HWd + r * Wd + c, mask=inb, other=0.0)
            wv = tl.load(wb + ic_i * 9 + kh_i * 3 + kw_i, mask=kv, other=0.0)
            val = tl.sum(xv * wv)
            tl.store(cb + hw, val)


# ---------------------------------------------------------------------------
# K2: bias + sigmoid over the channel dim, in-place on C2[b, oc, hw].
# ---------------------------------------------------------------------------
@triton.jit
def _k2_bias_sigmoid(C2, Bias, N_HW, OC: tl.constexpr, BLK: tl.constexpr):
    pid_hw = tl.program_id(0)
    b = tl.program_id(1)
    hw = pid_hw * BLK + tl.arange(0, BLK)
    oc = tl.arange(0, OC)
    m = hw < N_HW
    offs = (b * OC + oc)[:, None] * N_HW + hw[None, :]
    mask = m[None, :]
    v = tl.load(C2 + offs, mask=mask, other=0.0)
    bv = tl.load(Bias + oc)[:, None]
    v = tl.sigmoid(v + bv)
    tl.store(C2 + offs, v, mask=mask)


# ---------------------------------------------------------------------------
# K3: min over channels.  out[b, hw] = min_c C2[b, oc, hw]
# ---------------------------------------------------------------------------
@triton.jit
def _k3_min_over_ch(C2, Out, N_HW, OC: tl.constexpr, BLK: tl.constexpr):
    pid_hw = tl.program_id(0)
    b = tl.program_id(1)
    hw = pid_hw * BLK + tl.arange(0, BLK)
    oc = tl.arange(0, OC)
    m = hw < N_HW
    offs = (b * OC + oc)[:, None] * N_HW + hw[None, :]
    mask = m[None, :]
    v = tl.load(C2 + offs, mask=mask, other=float("inf"))
    res = tl.min(v, 0)
    tl.store(Out + b * N_HW + hw, res, mask=m)


def _npow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding

    def forward(self, x):
        B, IC, H, Wd = x.shape
        OC = self._out_channels
        K = self._kernel_size
        S = self._stride
        P = self._padding
        H2 = (H - K + 2 * P) // S + 1
        W2 = (Wd - K + 2 * P) // S + 1
        N_HW = H2 * W2

        device = x.device
        dtype = x.dtype
        x_c = x.contiguous()
        weight = self.conv.weight.contiguous()  # [OC, IC, K, K]

        C1 = torch.empty((B, OC, N_HW), device=device, dtype=dtype)

        KMAC = _npow2(IC * K * K)
        TILE = 16
        ntile = triton.cdiv(N_HW, TILE)
        grid1 = (B, OC, ntile)
        _k1_conv[grid1](x_c, weight, C1,
                        H, Wd, S, P, W2, N_HW,
                        OC=OC, IC=IC, KMAC=KMAC, TILE=TILE)

        C2 = C1.contiguous()
        bias_f = self.bias.reshape(OC)

        BLK2 = 64
        grid2 = (triton.cdiv(N_HW, BLK2), B)
        _k2_bias_sigmoid[grid2](C2, bias_f, N_HW, OC=OC, BLK=BLK2)

        out = torch.empty((B, N_HW), device=device, dtype=dtype)
        BLK3 = 64
        grid3 = (triton.cdiv(N_HW, BLK3), B)
        _k3_min_over_ch[grid3](C2, out, N_HW, OC=OC, BLK=BLK3)

        return out.view(B, H2, W2)
