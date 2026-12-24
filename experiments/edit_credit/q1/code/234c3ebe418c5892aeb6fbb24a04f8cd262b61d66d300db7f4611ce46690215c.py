import torch
import torch.nn as nn
import triton
import triton.language as tl


def _as_2(v):
    t = torch.as_tensor(v)
    if t.dim() == 0:
        return int(t.item()), int(t.item())
    a = [int(x) for x in t.reshape(-1).tolist()]
    while len(a) < 2:
        a.append(a[-1])
    return a[0], a[1]


def _as_1(v):
    return int(torch.as_tensor(v).reshape(-1)[0].item())


@triton.jit
def _conv2d_clamp_k(x_ptr, wt_ptr, bias_ptr, o_ptr,
                    N, Cin, H, W, Ho, Wo,
                    KH, KW, SH, SW, PH, PW, DH, DW,
                    CO, HAS_BIAS: tl.constexpr,
                    OC: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)
    base_out = pid_n * CO * Ho * Wo + pid_c * Ho * Wo
    off_h = pid_h * BH + tl.arange(0, BH)
    off_w = pid_w * BW + tl.arange(0, BW)
    mh_b = off_h < Ho
    mw_b = off_w < Wo
    acc = tl.zeros((BH, BW), tl.float32)
    for ci in tl.static_range(Cin):
        for kh in tl.static_range(KH):
            for kw in tl.static_range(KW):
                wval = tl.load(wt_ptr + pid_c * Cin * KH * KW + ci * KH * KW + kh * KW + kw)
                sh = off_h * SH + (kh - PH) * DH
                sw = off_w * SW + (kw - PW) * DW
                mh = (sh >= 0) & (sh < H)
                mw = (sw >= 0) & (sw < W)
                m = mh[:, None] & mw[None, :]
                xp = (pid_n * Cin + ci) * H * W + sh[:, None] * W + sw[None, :]
                x = tl.load(x_ptr + xp, mask=m & mh_b[:, None] & mw_b[None, :], other=0.0).to(tl.float32)
                acc += x * wval
    if HAS_BIAS:
        acc += tl.load(bias_ptr + pid_c)
    acc = tl.clamp(acc, 0.0, 1.0)
    omask = mh_b[:, None] & mw_b[None, :]
    tl.store(o_ptr + base_out + off_h[:, None] * Wo + off_w[None, :], acc.to(o_ptr.dtype.element_ty), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.KH, self.KW = _as_2(kernel_size)
        self.SH, self.SW = _as_2(stride)
        self.PH, self.PW = _as_2(padding)
        self.DH, self.DW = _as_2(dilation)
        self.has_bias = bool(bias)
        self.bias_reg = None
        if self.has_bias:
            self.bias_reg = nn.Parameter(torch.empty((out_channels,), dtype=torch.float32))

    def forward(self, x):
        N, Cin, H, W = x.shape
        CO = self.out_channels
        KH, KW = self.KH, self.KW
        SH, SW = self.SH, self.SW
        PH, PW = self.PH, self.PW
        DH, DW = self.DH, self.DW
        Ho = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        Wo = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1
        out = torch.empty((N, CO, Ho, Wo), device=x.device, dtype=x.dtype)
        if self.has_bias:
            b = torch.zeros(CO, device=x.device, dtype=torch.float32)
            b.fill_(_as_1(self.bias_reg))
        else:
            b = torch.zeros(CO, device=x.device, dtype=torch.float32)
        BH, BW = 16, 16
        nh = triton.cdiv(Ho, BH)
        nw = triton.cdiv(Wo, BW)
        grid = (N, CO, nh, nw)
        _conv2d_clamp_k[grid](
            x, x, b, out, N, Cin, H, W, Ho, Wo,
            KH, KW, SH, SW, PH, PW, DH, DW, CO,
            HAS_BIAS=self.has_bias, OC=CO, BH=BH, BW=BW,
            num_warps=4,
        )
        return out
