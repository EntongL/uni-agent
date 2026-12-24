import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_clamp_kernel(
    X, W, B, OUT,
    IC, OC, H, Wd, OH, OW,
    KH, KW, DH, DW, PH, PW,
    sXn, sXc, sXh, sXw,
    HAS_BIAS: tl.constexpr,
    BOH: tl.constexpr, BOW: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_nc = tl.program_id(1)

    npoh = tl.cdiv(OH, BOH)
    oh0 = (pid_t % npoh) * BOH
    ow0 = (pid_t // npoh) * BOW

    n = pid_nc // OC
    oc = pid_nc % OC

    oh_base = oh0 + tl.arange(0, BOH)
    ow_base = ow0 + tl.arange(0, BOW)

    w_base = W + oc * (IC * KH * KW)
    x_n = n * sXn
    acc = tl.zeros((BOH, BOW), dtype=X.dtype.element_ty)
    for t in tl.range(0, IC * KH * KW):
        icv = t // (KH * KW)
        rem = t % (KH * KW)
        kh = rem // KW
        kw = rem % KW
        wv = tl.load(w_base + t)
        ih = oh_base[None, :] + (kh * DH - PH)
        iw = ow_base[:, None] + (kw * DW - PW)
        m_ih = (ih >= 0) & (ih < H)
        m_iw = (iw >= 0) & (iw < Wd)
        msk = m_ih & m_iw
        offs_x = x_n + icv * sXc + ih * sXh + iw * sXw
        xv = tl.load(X + offs_x, mask=msk, other=0.0)
        acc += xv * wv

    if HAS_BIAS:
        bv = tl.load(B + oc)
        acc = acc + bv
    acc = tl.minimum(tl.maximum(acc, 0.0), 1.0)

    offs_o = ((n * OC + oc) * OH + oh_base[:, None]) * Wd + ow_base[None, :]
    msk_o = (oh_base[:, None] < OH) & (ow_base[None, :] < OW)
    tl.store(OUT + offs_o, acc, mask=msk_o)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.kh = self.kw = int(kernel_size)
        if isinstance(stride, (tuple, list)):
            self.sh, self.sw = int(stride[0]), int(stride[1])
        else:
            self.sh = self.sw = int(stride)
        if isinstance(padding, (tuple, list)):
            self.ph, self.pw = int(padding[0]), int(padding[1])
        else:
            self.ph = self.pw = int(padding)
        if isinstance(dilation, (tuple, list)):
            self.dh, self.dw = int(dilation[0]), int(dilation[1])
        else:
            self.dh = self.dw = int(dilation)
        self.has_bias = bool(bias)

        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            dilation=dilation, bias=bias
        )

    def forward(self, x):
        n, ic, H, Wd = x.shape
        oc = self.out_channels
        oh = (H + 2 * self.ph - self.dh * (self.kh - 1) - 1) // self.sh + 1
        ow = (Wd + 2 * self.pw - self.dw * (self.kw - 1) - 1) // self.sw + 1
        xc = x.contiguous()
        out = torch.empty((n, oc, oh, ow), device=x.device, dtype=x.dtype)

        w = self.conv2d.weight.contiguous()
        if self.has_bias:
            b = self.conv2d.bias
        else:
            b = self.conv2d.weight

        BOH = 8
        BOW = 32
        npoh = triton.cdiv(oh, BOH)
        npow = triton.cdiv(ow, BOW)
        grid = (npoh * npow, n * oc)
        _conv2d_clamp_kernel[grid](
            xc, w, b, out,
            ic, oc, H, Wd, oh, ow,
            self.kh, self.kw, self.dh, self.dw, self.ph, self.pw,
            xc.stride(0), xc.stride(1), xc.stride(2), xc.stride(3),
            HAS_BIAS=self.has_bias,
            BOH=BOH, BOW=BOW,
        )
        return out
