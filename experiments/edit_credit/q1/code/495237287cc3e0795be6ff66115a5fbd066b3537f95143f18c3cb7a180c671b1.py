import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _im2col_kernel(
    x_ptr,
    im2col_ptr,
    H,
    W,
    L,
    KH,
    KW,
    DH,
    DW,
    PH,
    PW,
    SH,
    SW,
    BLK_T: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = (b * c + c) * (KH * KW * L)
    tvec = tl.arange(0, BLK_T)
    lm = tvec < L
    i = tvec // L
    j = tvec - i * L
    for a in tl.static_range(KH):
        r = i * SH + (a * DH) - PH
        for bb in tl.static_range(KW):
            s = j * SW + (bb * DW) - PW
            mm = lm & (r >= 0) & (r < H) & (s >= 0) & (s < W)
            v = tl.load(x_ptr + (b * H + r) * W + s, mask=mm, other=0.0)
            tl.store(im2col_ptr + base + ((a * KW) + bb) * L + tvec, v, mask=mm)


@triton.jit
def _prod_kernel(
    im2col_ptr,
    out_ptr,
    L,
    C,
    KH,
    KW,
    BLK_T: tl.constexpr,
):
    b = tl.program_id(0)
    tvec = tl.arange(0, BLK_T)
    lm = tvec < L
    acc = tl.full([BLK_T], 1.0, tl.float32)
    for c in tl.range(C):
        for a in tl.range(KH):
            for bb in tl.range(KW):
                off = ((b * C + c) * (KH * KW) + a * KW + bb) * L + tvec
                v = tl.load(im2col_ptr + off, mask=lm, other=1.0)
                acc = acc * v.to(tl.float32)
    tl.store(out_ptr + b * L + tvec, acc.to(out_ptr.dtype.element_ty), mask=lm)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kernel_size
        dh, dw = self.dilation
        ph, pw = self.padding
        sh, sw = self.stride
        M = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        N = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        L = M * N
        im2col = torch.empty((B, C, kh * kw, L), device=x.device, dtype=x.dtype)
        out = torch.empty((B, C * kh * kw, L), device=x.device, dtype=x.dtype)
        BLK_T = triton.next_power_of_2(max(1, L))
        _im2col_kernel[(B, C)](
            x, im2col, H, W, L, kh, kw, dh, dw, ph, pw, sh, sw, BLK_T=BLK_T,
        )
        _prod_kernel[(B,)](
            im2col, out, L, C, kh, kw, BLK_T=BLK_T,
        )
        return out
