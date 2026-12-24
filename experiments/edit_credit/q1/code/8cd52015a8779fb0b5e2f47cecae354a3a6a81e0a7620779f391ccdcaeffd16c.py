import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    X, OUT,
    N, H, W, L,
    C: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    DH, DW, PH, PW, SH, SW,
    Wl,
    BLK_L: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_l = tl.program_id(2)
    l0 = pid_l * BLK_L

    offs_l = tl.arange(0, BLK_L)
    inb = (l0 + offs_l) < L

    r = (l0 + offs_l) // Wl
    c = (l0 + offs_l) % Wl
    i0 = r * SH - PH
    j0 = c * SW - PW

    best = tl.full((BLK_L,), float("inf"), tl.float32)
    for i in range(KH):
        h = i0 + i * DH
        in_h = (h >= 0) & (h < H)
        for j in range(KW):
            w = j0 + j * DW
            in_w = (w >= 0) & (w < W)
            valid = inb & in_h & in_w
            # single contiguous 1-D gather over the BLK_L columns (channel pid_c)
            xptr = X + (pid_b * C + pid_c) * (H * W) + h * W + w
            xv = tl.load(xptr, mask=valid, other=float("inf"))
            best = tl.minimum(best, xv)

    optr = OUT + pid_b * L + (l0 + offs_l)
    tl.atomic_min(optr, best, mask=inb)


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
        N, C, H, W = (int(v) for v in x.shape)
        kh, kw, dh, dw = self.kh, self.kw, self.dh, self.dw
        ph, pw, sh, sw = self.ph, self.pw, self.sh, self.sw
        Hf = H + 2 * ph
        Wf = W + 2 * pw
        Rh = (Hf - (dh * (kh - 1) + 1)) // sh + 1
        Rw = (Wf - (dw * (kw - 1) + 1)) // sw + 1
        L = int(Rh * Rw)
        out = torch.empty((N, L), dtype=x.dtype, device=x.device)
        out.fill_(float("inf"))

        BLK_L = 64
        num_tiles = triton.cdiv(L, BLK_L)
        grid = (C, N, num_tiles)
        _unfold_min_kernel[grid](
            x, out,
            N, H, W, L,
            C=C, KH=kh, KW=kw,
            DH=dh, DW=dw, PH=ph, PW=pw, SH=sh, SW=sw,
            Wl=Rw,
            BLK_L=BLK_L,
        )
        return out
