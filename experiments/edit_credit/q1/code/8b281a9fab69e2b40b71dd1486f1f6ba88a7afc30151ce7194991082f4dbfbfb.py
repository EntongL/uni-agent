import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    kh, kw,
    dh, dw,
    ph, pw,
    sh, sw,
    OH, OW,
    L,
    total,
    CK: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    # flat 1D patch layout: col = c * (kh*kw) + j, j = kh*kw + kw
    j = tl.arange(0, TILE)
    in_j = j < CK
    c = j // (kh * kw)
    r = (j - c * (kh * kw)) // kw
    s = (j - c * (kh * kw)) - r * kw

    for it in tl.range(pid, total, npg):
        active = it < total
        b = it // L
        l = it - b * L
        oh = l // OW
        ow = l - oh * OW

        top = oh * sh - ph
        left = ow * sw - pw

        sr = top + r * dh
        sc = left + s * dw
        sc = tl.where(in_j, sc, 0)

        valid = active & in_j & (sr >= 0) & (sr < H) & (sc >= 0) & (sc < W)

        base = x_ptr + b * (C * H * W) + c * (H * W) + sr * W + sc
        val = tl.load(base, mask=valid, other=float("inf"))
        m = tl.min(val, axis=0)

        optr = out_ptr + it
        tl.store(optr, m, mask=active)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kh = int(kernel_size[0])
        self.kw = int(kernel_size[1])
        self.dh = int(dilation[0])
        self.dw = int(dilation[1])
        self.ph = int(padding[0])
        self.pw = int(padding[1])
        self.sh = int(stride[0])
        self.sw = int(stride[1])

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        dh, dw = self.dh, self.dw
        ph, pw = self.ph, self.pw
        sh, sw = self.sh, self.sw

        OH = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        OW = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        L = OH * OW
        total = B * L
        CK = C * kh * kw

        out = torch.empty((B, L), device=x.device, dtype=x.dtype)

        TILE = triton.next_power_of_2(CK)
        grid = (256,)
        _unfold_min_kernel[grid](
            x, out,
            B, C, H, W,
            kh, kw,
            dh, dw,
            ph, pw,
            sh, sw,
            OH, OW,
            L,
            total,
            CK=CK,
            TILE=TILE,
        )
        return out
