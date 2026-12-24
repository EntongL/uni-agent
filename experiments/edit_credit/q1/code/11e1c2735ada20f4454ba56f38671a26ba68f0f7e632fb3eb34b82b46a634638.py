import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kern(
    xp, op, C, HW, C3, L, Lp, KSHH, KSHW, BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    pb = pid // Lp
    p0 = pid - pb * Lp
    xp = xp + pb * (C * HW)
    op = op + pb * L
    l0 = p0 * BLK
    r0 = l0 // KSHW
    l1 = l0 + tl.arange(0, BLK)
    im = l1 < L
    l2 = tl.where(im, l1, 0)
    w0 = l2 % KSHW
    h0 = l2 // KSHW
    hh = h0 * KSHW
    ww = w0
    i = tl.where((h0 >= 1) & (h0 + 1 <= KSHH), 1.0, 0.0)
    j = tl.where((w0 >= 1) & (w0 + 1 <= KSHW), 1.0, 0.0)
    ij = i * j
    g = tl.zeros((BLK,), tl.float32)
    v1 = tl.load(xp + hh + ww + 1, mask=im, other=1.0)
    for cc in tl.static_range(0, C3):
        c0 = cc * HW
        for a in tl.static_range(0, 3):
            ar = a * KSHW
            for b in tl.static_range(0, 3):
                x = tl.load(xp + c0 + (hh + ar) + ww + b, mask=im, other=1.0)
                x = tl.where((cc < C) & im, x, 1.0)
                x = tl.where((a == 1) & (b == 1), x, 1.0)
                g = g * x
    g = tl.where(ij > 0.0, g, 0.0)
    v1 = tl.where(ij > 0.0, v1, 0.0)
    o1 = g * v1
    o1 = tl.where(im, o1, 0.0)
    tl.store(op + l2, o1, mask=im)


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
        k0, k1 = self.kernel_size
        d0, d1 = self.dilation
        p0, p1 = self.padding
        s0, s1 = self.stride
        HW = H * W
        KSHH = (H + 2 * p0 - d0 * (k0 - 1) - 1) // s0 + 1
        KSHW = (W + 2 * p1 - d1 * (k1 - 1) - 1) // s1 + 1
        L = KSHH * KSHW
        out = torch.empty((B, L), device=x.device, dtype=x.dtype)
        BLK = _p2(L)
        if BLK < 32:
            BLK = 32
        Lp = (L + BLK - 1) // BLK
        grid = (B * Lp,)
        _kern[grid](x, out, C, HW, _p2(C), L, Lp, KSHH, KSHW, BLK=BLK)
        return out
