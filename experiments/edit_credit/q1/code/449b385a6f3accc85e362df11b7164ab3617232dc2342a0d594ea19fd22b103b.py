import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, out_ptr,
    C, H, W, L, W_out, T,
    ds, ph, pw, sh, sw,
    kHk: tl.constexpr, kWk: tl.constexpr,
    BT: tl.constexpr, NUM: tl.constexpr,
):
    pid0 = tl.program_id(0)
    b = tl.program_id(1)
    xbase = x_ptr + b * (C * H * W)
    outbase = out_ptr + b * (C * kHk * kWk * L)
    ntiles = tl.cdiv(T, BT)
    tile = pid0
    while tile < ntiles:
        offs = tile * BT + tl.arange(0, BT)
        ok = offs < T
        offs_s = tl.where(ok, offs, 0)

        oc = offs_s // L
        l = offs_s % L
        c = oc // (kHk * kWk)
        rem = oc % (kHk * kWk)
        kh = rem // kWk
        kw = rem % kWk
        ho = l // W_out
        wo = l % W_out
        in_h = ho * sh - ph + kh * ds
        in_w = wo * sw - pw + kw * ds
        valid = ok & (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

        xaddr = c * (H * W) + in_h * W + in_w
        val = tl.load(xbase + xaddr, mask=valid, other=0.0)
        val = tl.maximum(val, 0.0)
        tl.store(outbase + offs_s, val, mask=ok)
        tile += NUM


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        ks = self.kernel_size
        ds = self.dilation
        ph = pw = self.padding
        sh = sw = self.stride
        kH = kW = ks
        H_out = (H + 2 * ph - ds * (kH - 1) - 1) // sh + 1
        W_out = (W + 2 * pw - ds * (kW - 1) - 1) // sw + 1
        L = H_out * W_out
        out = torch.empty((B, C * kH * kW, L), device=x.device, dtype=x.dtype)

        BT = 128
        NUM = 256
        T = C * kH * kW * L
        grid = (NUM, B)
        _relu_unfold_kernel[grid](
            x, out,
            C, H, W, L, W_out, T,
            ds, ph, pw, sh, sw,
            kHk=kH, kWk=kW,
            BT=BT, NUM=NUM,
        )
        return out
