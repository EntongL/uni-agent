import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kern(
    xp, op,
    C, H, W, HW,
    C3, L, Lp,
    KS, KD, KP, KSTR,
    KS2, KD2, KP2, KSTR2,
    BLD: tl.constexpr,
):
    pid = tl.program_id(0)
    pidb = pid // Lp
    p0 = pid - pidb * Lp
    base = xp + pidb * (C * HW)
    ob = op + pidb * L
    i = p0 + tl.arange(0, BLD)
    im = i < L
    i = tl.where(im, i, 0)
    w = i % W
    h = i // W
    i2 = i * W + w
    p2 = i2 - KP2
    p3 = p2 + KS2
    h1 = h - KP
    h3 = h1 + KS
    w1 = w - KP2
    w3 = w1 + KS2
    v = tl.load(base + i2 + 1, mask=im, other=1.0)
    c0 = 0.0
    for a in tl.static_range(0, KD):
        c0 = tl.maximum(c0, tl.sum(tl.load(base + (h1 + a * KD) * W + p2, mask=im, other=0.0), 0))
    c1 = 0.0
    for a in tl.static_range(0, KD):
        c1 = tl.maximum(c1, tl.sum(tl.load(base + (h1 + a * KD) * W + w3, mask=im, other=0.0), 0))
    c2 = 0.0
    for a in tl.static_range(0, KD):
        c2 = tl.maximum(c2, tl.sum(tl.load(base + h3 * W + p2, mask=im, other=0.0), 0))
    p3 = 1.0
    for a in tl.static_range(0, KD):
        p3 = p3 * tl.load(base + (h1 + a * KD) * W + p3, mask=im, other=1.0)
    p2 = 1.0
    for a in tl.static_range(0, KD):
        p2 = p2 * tl.load(base + (h1 + a * KD) * W + p2, mask=im, other=1.0)
    p3 = tl.where(c2 > 0, p3, 0.0)
    p2 = tl.where(c1 > 0, p2, 0.0)
    p2 = p2 * tl.load(base + h3 * W + i2, mask=im, other=1.0)
    p2 = tl.where(c0 > 0, p2, 0.0)
    r = tl.where((w >= KP2) & (w + KS2 <= W), 1.0, 0.0)
    c = tl.where((h >= KP) & (h + KS <= H), 1.0, 0.0)
    p3 = tl.where(r > 0.0, p3, 0.0)
    p2 = tl.where(c > 0.0, p2, 0.0)
    v = tl.where(r > 0.0, v, 0.0)
    prod = p3 * p2 * v
    prod = tl.where(im, prod, 0.0)
    tl.store(ob + i, prod, mask=im)


def _p2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(int(t) for t in kernel_size)
        self.dilation = tuple(int(t) for t in dilation)
        self.padding = tuple(int(t) for t in padding)
        self.stride = tuple(int(t) for t in stride)

    def forward(self, x):
        B, C, H, W = x.shape
        ks0, ks1 = self.kernel_size
        kd0, kd1 = self.dilation
        kp0, kp1 = self.padding
        st0, st1 = self.stride
        HW = H * W
        Hl = (H + 2 * kp0 - kd0 * (ks0 - 1) - 1) // st0 + 1
        Wl = (W + 2 * kp1 - kd1 * (ks1 - 1) - 1) // st1 + 1
        L = Hl * Wl
        out = torch.empty((B, L), device=x.device, dtype=x.dtype)
        BLD = _p2(L)
        if BLD < 32:
            BLD = 32
        Lp = (L + BLD - 1) // BLD
        grid = (B * Lp,)
        _kern[grid](
            x, out, C, H, W, HW,
            _p2(C), L, Lp,
            ks0, kd0, kp0, st0,
            ks1, kd1, kp1, st1,
            BLD=BLD,
        )
        return out
