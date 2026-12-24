import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamped_kx(kx, dh, ph, dhph):
    return kx - dhph


@triton.jit
def _direct_conv_clamp_kernel(
    xp, wp, bp, op, B, C_in, C_out, H, W, KH, KW, oh, ow, ohh, oww,
    sh, sw, dh, dw, ph, pw, dhph, dhpw,
    has_bias,
    OC_BLOCK,
    BH, BW,
):
    pid = tl.program_id(0)
    b = pid // (C_out * ohh * oww)
    rem = pid % (C_out * ohh * oww)
    oc0 = rem // (ohh * oww)
    r2 = rem % (ohh * oww)
    hh = r2 // oww
    hw = r2 % oww
    oc_end = tl.minimum(oc0 + OC_BLOCK, C_out)
    oh0 = hh * BH
    oh_e = tl.minimum(oh0 + BH, oh)
    ow0 = hw * BW
    ow_e = tl.minimum(ow0 + BW, ow)
    oho = oh0 + tl.arange(0, BH)
    owo = ow0 + tl.arange(0, BW)
    masko = (oho < oh_e)[:, None] & (owo < ow_e)[None, :]
    srcrowv = (oho * sh + _clamped_kx(0, dh, ph, dhph))
    srccolv = (owo * sw + _clamped_kx(0, dw, pw, dhpw))
    rowin0 = (srcrowv >= 0) & (srcrowv < H)
    colin0 = (srccolv >= 0) & (srccolv < W)
    bxp = xp + b * C_in * H * W
    for oc in range(oc0, oc_end):
        acc = tl.zeros((BH, BW), tl.float32)
        for ci in tl.static_range(C_in):
            for kh in tl.static_range(KH):
                for kw in tl.static_range(KW):
                    rmask = rowin0 & (_clamped_kx(kh, dh, ph, dhph) >= 0) & (_clamped_kx(kh, dh, ph, dhph) < H)
                    cmask = colin0 & (_clamped_kx(kw, dw, pw, dhpw) >= 0) & (_clamped_kx(kw, dw, pw, dhpw) < W)
                    wrow = (oc * C_in + ci) * KH * KW + kh * KW + kw
                    wsc = tl.load(wp + wrow)
                    xrow = bxp + ci * H * W
                    for ii in range(BH):
                        i0 = tl.arange(0, BW)
                        jrow = ii + tl.zeros_like(i0)
                        mrow = rmask[jrow]
                        mcol = cmask[i0]
                        rr = (oh0 + ii) * sh + _clamped_kx(kh, dh, ph, dhph)
                        cc = ow0 + i0 * sw + _clamped_kx(kw, dw, pw, dhpw)
                        mfull = (mrow & mcol & masko[jrow])
                        xptrv = xrow + rr * W + cc
                        xv = tl.load(xptrv, mask=mfull, other=0.0)
                        acc += xv * wsc
        if has_bias:
            bv = tl.load(bp + oc)
            acc += bv
        acc = tl.maximum(acc, 0.0)
        acc = tl.minimum(acc, 1.0)
        opb = op + (b * C_out + oc) * oh * ow
        outp = opb + oho[:, None] * ow + owo[None, :]
        tl.store(outp, acc, mask=masko)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        with torch.no_grad():
            self.w32 = self.conv2d.weight.detach().float().contiguous()
            self.b32 = self.conv2d.bias.detach().float().contiguous() if self.conv2d.bias is not None else None
        self.C_in = in_channels
        self.C_out = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.KH = int(kernel_size[0]); self.KW = int(kernel_size[1])
        else:
            self.KH = int(kernel_size); self.KW = int(kernel_size)
        if isinstance(stride, (tuple, list)):
            self.sh = int(stride[0]); self.sw = int(stride[1])
        else:
            self.sh = int(stride); self.sw = int(stride)
        if isinstance(padding, (tuple, list)):
            self.ph = int(padding[0]); self.pw = int(padding[1])
        else:
            self.ph = int(padding); self.pw = int(padding)
        if isinstance(dilation, (tuple, list)):
            self.dh = int(dilation[0]); self.dw = int(dilation[1])
        else:
            self.dh = int(dilation); self.dw = int(dilation)
        self.has_bias = self.b32 is not None
        self.BH = 16
        self.BW = 16
        self.OC_BLOCK = 1

    def forward(self, x):
        dev = x.device
        B, C_in, H, W = x.shape
        C_out = self.C_out
        KH, KW = self.KH, self.KW
        sh, sw = self.sh, self.sw
        ph, pw = self.ph, self.pw
        dh, dw = self.dh, self.dw
        dhph = dh * ph
        dhpw = dw * pw
        oh = (H + 2 * ph - dh * (KH - 1) - 1) // sh + 1
        ow = (W + 2 * pw - dw * (KW - 1) - 1) // sw + 1
        x32 = x.detach().to(dev, torch.float32).contiguous()
        w32 = self.w32.to(dev, torch.float32).contiguous()
        b32 = self.b32.to(dev, torch.float32).contiguous() if self.b32 is not None else w32
        out32 = torch.empty((B, C_out, oh, ow), device=dev, dtype=torch.float32)
        BH, BW = self.BH, self.BW
        ohh = triton.cdiv(oh, BH)
        oww = triton.cdiv(ow, BW)
        grid = (B * C_out * ohh * oww,)
        _direct_conv_clamp_kernel[grid](
            x32, w32, b32, out32, B, C_in, C_out, H, W, KH, KW, oh, ow, ohh, oww,
            sh, sw, dh, dw, ph, pw, dhph, dhpw,
            self.has_bias, self.OC_BLOCK, BH, BW,
        )
        return out32.to(x.dtype)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [3, 64, (3, 5), 1, (1, 2), (1, 1), True]
