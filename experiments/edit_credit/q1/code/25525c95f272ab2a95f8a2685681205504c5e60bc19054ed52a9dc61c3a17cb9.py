import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    X, OUT,
    C, H, W, Ho, Wo,
    kh, kw, dh, dw, ph, pw, sh, sw,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < (Ho * Wo)
    o_h = offs // Wo
    o_w = offs % Wo

    base = X + pid * C * H * W
    HW = H * W

    # Seed acc with the first window tap (c=0, ky=0, kx=0): a real, in-bounds load.
    iy0 = (o_h + ph) * sh
    ix0 = (o_w + pw) * sw
    iy0 = tl.maximum(0, iy0)
    ix0 = tl.maximum(0, ix0)
    iy0 = tl.minimum(H - 1, iy0)
    ix0 = tl.minimum(W - 1, ix0)
    inb0 = (o_h + ph >= 0) & (o_h + ph < H) & (o_w + pw >= 0) & (o_w + pw < W) & mask
    acc = tl.load(base + iy0 * W + ix0, mask=inb0)

    # Remaining taps: flat window index t in [1, M), unrolled statically.
    for t in tl.static_range(1, M):
        c = t // (kh * kw)
        r = t % (kh * kw)
        ky = r // kw
        kx = r % kw
        iy = (o_h + ph - ky * dh) * sh
        ix = (o_w + pw - kx * dw) * sw
        inb = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W) & mask
        lin = iy * W + ix
        lin = tl.maximum(0, lin)
        lin = tl.minimum(HW - 1, lin)
        ptr = base + c * HW + lin
        v = tl.load(ptr, mask=inb)
        acc = tl.minimum(acc, v)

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
            M=C * self.kh * self.kw,
            BLOCK=BLOCK,
        )
        return out
