import torch
import torch.nn as nn
import triton
import triton.language as tl


def _pair(v):
    t = torch.as_tensor(v)
    if t.dim() == 0:
        iv = int(t.item())
        return iv, iv
    a = [int(z) for z in t.reshape(-1).tolist()]
    while len(a) < 2:
        a.append(a[-1])
    return a[0], a[1]


@triton.jit
def _conv2d_clamp(x_ptr, wt_ptr, bs_ptr, o_ptr,
                  Cin, H, W, Ho, Wo,
                  KH, KW, SH, SW, PH, PW, DH, DW, CO,
                  HAS_BIAS: tl.constexpr,
                  TH: tl.constexpr, TW: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)
    rH = tl.arange(0, TH)
    rW = tl.arange(0, TW)
    ho = pid_h * TH + rH
    wo = pid_w * TW + rW
    inb_h = ho < Ho
    inb_w = wo < Wo
    acc = tl.zeros((TH, TW), dtype=tl.float32)
    for ci in tl.range(Cin):
        cin_base = (pid_n * Cin + ci) * H * W
        wrow_base = pid_co * Cin * KH * KW + ci * KH * KW
        for kh in tl.range(KH):
            sh = ho * SH + kh * DH - PH
            shb = (sh >= 0) & (sh < H)
            sh_safe = tl.where(shb, sh, 0)
            for kw in tl.range(KW):
                wv = tl.load(wt_ptr + wrow_base + kh * KW + kw)
                sw = wo * SW + kw * DW - PW
                swb = (sw >= 0) & (sw < W)
                sw_safe = tl.where(swb, sw, 0)
                mv = (shb[:, None] & swb[None, :]) & (inb_h[:, None] & inb_w[None, :])
                offs = cin_base + sh_safe[:, None] * W + sw_safe[None, :]
                xv = tl.load(x_ptr + offs, mask=mv, other=0.0).to(tl.float32)
                acc += xv * wv
    if HAS_BIAS:
        bv = tl.load(bs_ptr + pid_co)
        acc += bv
    acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(acc, 1.0)
    obase = pid_n * CO * Ho * Wo + pid_co * Ho * Wo
    ooff = obase + ho[:, None] * Wo + wo[None, :]
    omask = inb_h[:, None] & inb_w[None, :]
    tl.store(o_ptr + ooff, acc.to(o_ptr.dtype.element_ty), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, dilation=dilation, bias=bias,
        )
        self.Cin = int(in_channels)
        self.CO = int(out_channels)
        self.KH, self.KW = _pair(kernel_size)
        self.SH, self.SW = _pair(stride)
        self.PH, self.PW = _pair(padding)
        self.DH, self.DW = _pair(dilation)
        self.has_bias = bool(bias)

    def forward(self, x):
        N, Cin, H, W = x.shape
        CO = self.CO
        KH, KW = self.KH, self.KW
        SH, SW = self.SH, self.SW
        PH, PW = self.PH, self.PW
        DH, DW = self.DH, self.DW
        Ho = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        Wo = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1
        out = torch.empty((N, CO, Ho, Wo), device=x.device, dtype=x.dtype)
        wt = self.conv2d.weight
        bs = self.conv2d.bias if self.has_bias else wt
        TH, TW = 16, 16
        nh = (Ho + TH - 1) // TH
        nw = (Wo + TW - 1) // TW
        grid = (N, CO, nh, nw)
        _conv2d_clamp[grid](
            x, wt, bs, out,
            Cin, H, W, Ho, Wo,
            KH, KW, SH, SW, PH, PW, DH, DW, CO,
            HAS_BIAS=self.has_bias, TH=TH, TW=TW,
            num_warps=4,
        )
        return out
