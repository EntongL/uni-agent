import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    X, OUT,
    C, H, W, Ho, Wo,
    kh, kw, dh, dw, ph, pw, sh, sw,
    MAXC: tl.constexpr, MAXKH: tl.constexpr, MAXKW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < (Ho * Wo)
    o_h = offs // Wo
    o_w = offs % Wo

    HW = H * W
    HWm1 = HW - 1
    base = X + pid * HW
    INF = tl.full((BLOCK,), float('inf'), dtype=tl.float32)
    acc = tl.minimum(INF, INF)

    for c in tl.static_range(MAXC):
        for ky in tl.static_range(MAXKH):
            for kx in tl.static_range(MAXKW):
                in_win = (c < C) & (ky < kh) & (kx < kw)
                iy = (o_h + ph - ky * dh) * sh
                ix = (o_w + pw - kx * dw) * sw
                valid = in_win & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W) & mask
                # Clamp the linear index into [0, HW-1] so the load address is
                # always inside the tensor even for padded / out-of-window taps.
                lin = iy * W + ix
                lin = tl.maximum(0, lin)
                lin = tl.minimum(HWm1, lin)
                ptr = base + c * HW + lin
                val = tl.load(ptr, mask=valid)
                val = tl.where(valid, val, INF)
                acc = tl.minimum(acc, val)

    optr = OUT + pid * Ho * Wo + offs
    tl.store(optr, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.kh = self.kw = int(kernel_size)
        if isinstance(dilation, (tuple, list)):
            self.dh, self.dw = int(dilation[0]), int(dilation[1])
        else:
            self.dh = self.dw = int(dilation)
        if isinstance(padding, (tuple, list)):
            self.ph, self.pw = int(padding[0]), int(padding[1])
        else:
            self.ph = self.pw = int(padding)
        if isinstance(stride, (tuple, list)):
            self.sh, self.sw = int(stride[0]), int(stride[1])
        else:
            self.sh = self.sw = int(stride)

    def forward(self, x):
        N, C, H, W = x.shape
        Ho = (H + 2 * self.ph - self.dh * (self.kh - 1) - 1) // self.sh + 1
        Wo = (W + 2 * self.pw - self.dw * (self.kw - 1) - 1) // self.sw + 1
        out = torch.empty((N, 1, Ho, Wo), device=x.device, dtype=x.dtype)
        x = x.contiguous()
        total = N * Ho * Wo
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _unfold_min_kernel[grid](
            x, out, C, H, W, Ho, Wo,
            self.kh, self.kw, self.dh, self.dw, self.ph, self.pw, self.sh, self.sw,
            MAXC=C, MAXKH=self.kh, MAXKW=self.kw,
            BLOCK=BLOCK,
        )
        return out
