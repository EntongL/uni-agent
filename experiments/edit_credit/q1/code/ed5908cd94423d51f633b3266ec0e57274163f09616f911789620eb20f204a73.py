import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    X, OUT,
    N, C, H, W, L,
    KH, KW, DH, DW, PH, PW, SH, SW,
    Wl,
    BLK_L: tl.constexpr,
    BLK_C: tl.constexpr,
    BLK_H: tl.constexpr,
    BLK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_l = tl.program_id(1)
    l0 = pid_l * BLK_L

    offs_l = l0 + tl.arange(0, BLK_L)
    inb = offs_l < L

    r = offs_l // Wl
    c = offs_l % Wl
    i0 = r * SH - PH
    j0 = c * SW - PW

    best = tl.full((BLK_L,), float("inf"), tl.float32)

    for ic in tl.static_range(C):
        for i in tl.static_range(KH):
            h = i0 + i * DH
            in_h = (h >= 0) & (h < H)
            for j in tl.static_range(KW):
                w = j0 + j * DW
                in_w = (w >= 0) & (w < W)
                valid = inb & in_h & in_w
                offs_c = tl.arange(0, BLK_C)
                offs_h = tl.arange(0, BLK_H)
                offs_w = tl.arange(0, BLK_W)
                hmask = (offs_h == 0) & in_h
                wmask = (offs_w == 0) & in_w
                cmask = (offs_c < C) & (offs_c == ic)
                xptr = X + (pid_b * C + offs_c[:, None, None]) * (H * W) \
                       + (h + offs_h[None, :, None]) * W \
                       + (w + offs_w[None, None, :])
                xv = tl.load(xptr, mask=cmask[:, None, None] & hmask[None, :, None] & wmask[None, None, :], other=float("inf"))
                xv = tl.reshape(xv, (BLK_L, BLK_C * BLK_H * BLK_W))
                xv = tl.where(valid[:, None], xv, float("inf"))
                m = tl.min(xv, axis=1)
                best = tl.minimum(best, m)

    optr = OUT + pid_b * L + offs_l
    tl.store(optr, best, mask=inb)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        kh, kw = kernel_size
        dh, dw = dilation
        ph, pw = padding
        sh, sw = stride
        self.kh = int(kh)
        self.kw = int(kw)
        self.dh = int(dh)
        self.dw = int(dw)
        self.ph = int(ph)
        self.pw = int(pw)
        self.sh = int(sh)
        self.sw = int(sw)

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw, dh, dw = self.kh, self.kw, self.dh, self.dw
        ph, pw, sh, sw = self.ph, self.pw, self.sh, self.sw
        Hf = H + 2 * ph
        Wf = W + 2 * pw
        Rh = (Hf - (dh * (kh - 1) + 1)) // sh + 1
        Rw = (Wf - (dw * (kw - 1) + 1)) // sw + 1
        L = Rh * Rw
        out = torch.empty((N, L), dtype=x.dtype, device=x.device)

        BLK_L = 64
        BLK_C = 1
        BLK_H = 1
        BLK_W = 1
        grid = (N, triton.cdiv(L, BLK_L))
        _unfold_min_kernel[grid](
            x, out,
            N, C, H, W, L,
            kh, kw, dh, dw, ph, pw, sh, sw,
            Rw,
            BLK_L=BLK_L, BLK_C=BLK_C, BLK_H=BLK_H, BLK_W=BLK_W,
        )
        return out
