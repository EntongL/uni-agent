import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_clamp_kernel(xptr, wptr, bptr, optr, H, W, M,
                       BH, BW,
                       C_in: tl.constexpr, C_out: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                       ph, pw, dh, dw, oh, ow, has_b: tl.constexpr):
    pid = tl.program_id(0)
    oc0 = pid // M
    oc_end = oc0 + 1
    hh = pid % M
    hh_end = hh + 1
    oh0 = hh * BH
    oh_e = tl.minimum(oh0 + BH, oh)
    ow0 = hh * BW
    ow_e = tl.minimum(ow0 + BW, ow)
    oho = oh0 + tl.arange(0, BH)
    owo = ow0 + tl.arange(0, BW)
    masko = (oho < oh_e)[:, None] & (owo < ow_e)[None, :]
    acc = tl.zeros((BH, BW), tl.float32)
    for oc in range(oc0, oc_end):
        for ci in tl.static_range(C_in):
            for kh in tl.static_range(KH):
                for kw in tl.static_range(KW):
                    gho = (oho + dh * (kh - ph)) * W
                    gwo = (owo + dw * (kw - pw))
                    maskp = ((oho + dh * (kh - ph)) >= 0) & ((oho + dh * (kh - ph)) < H) & ((owo + dw * (kw - pw)) >= 0) & ((owo + dw * (kw - pw)) < W) & masko
                    bidx = (hh % M) * C_in + ci
                    xptr2 = xptr + bidx * H * W
                    wptr2 = wptr + (oc * C_in + ci) * KH * KW
                    woff = kh * KW + kw
                    for ii in range(BH):
                        i0 = tl.arange(0, BW)
                        jrow = ii + tl.zeros_like(i0)
                        maskr = ((oho + dh * (kh - ph))[jrow] >= 0) & ((oho + dh * (kh - ph))[jrow] < H) & ((owo + dw * (kw - pw)) >= 0) & ((owo + dw * (kw - pw)) < W) & masko[jrow]
                        base2 = gho[jrow] + bidx * H * W
                        xv = tl.load(xptr2 + base2 + (owo + dw * (kw - pw))[i0] + 0, mask=maskr & (i0 < BW), other=0.0)
                        wt = tl.load(wptr2 + woff)
                        acc += xv * wt
        if has_b:
            bv = tl.load(bptr + oc)
            acc += bv
        acc = tl.maximum(acc, 0.0)
        acc = tl.minimum(acc, 1.0)
        baseo = ((hh % M) * C_out + oc) * oh * ow
        outp = optr + baseo + oho[:, None] * ow + owo[None, :]
        tl.store(outp, acc, mask=masko)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        with torch.no_grad():
            self.w32 = self.conv2d.weight.detach().float().contiguous()
            self.b32 = self.conv2d.bias.detach().float().contiguous() if self.conv2d.bias is not None else None
            self.wf = self.conv2d.weight.detach().contiguous()
            self.bf = self.conv2d.bias.detach().contiguous() if self.conv2d.bias is not None else None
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

    def forward(self, x):
        dev = x.device
        B, C_in, H, W = x.shape
        C_out = self.C_out
        KH, KW, sh, sw = self.KH, self.KW, self.sh, self.sw
        ph, pw, dh, dw = self.ph, self.pw, self.dh, self.dw
        oh = (H + 2 * ph - dh * (KH - 1) - 1) // sh + 1
        ow = (W + 2 * pw - dw * (KW - 1) - 1) // sw + 1
        x2 = x.detach().float().contiguous()
        oc = self.w32 if x2.dtype == torch.float32 else self.conv2d.weight.detach().float().contiguous()
        bf = self.b32 if x2.dtype == torch.float32 else (self.conv2d.bias.detach().float().contiguous() if self.conv2d.bias is not None else None)
        x32 = x2.to(dev, torch.float32)
        oc32 = oc.to(dev, torch.float32).contiguous()
        bf32 = bf.to(dev, torch.float32).contiguous() if bf is not None else bf
        out32 = torch.empty((B, C_out, oh, ow), device=dev, dtype=torch.float32)
        BH, BW = self.BH, self.BW
        M = triton.cdiv(oh, BH) * triton.cdiv(ow, BW)
        grid = (B * C_out * M,)
        _conv_clamp_kernel[grid](x32, oc32, bf32 if bf32 is not None else oc32, out32, H, W, M, BH, BW, C_in, C_out, KH, KW, ph, pw, dh, dw, oh, ow, bf32 is not None)
        return out32.to(x.dtype)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [3, 64, (3, 5), 1, (1, 2), (1, 1), True]
