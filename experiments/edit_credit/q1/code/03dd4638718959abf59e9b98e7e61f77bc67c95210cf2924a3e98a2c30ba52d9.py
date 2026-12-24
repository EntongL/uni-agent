import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_clamp_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    N, C_in, H, W, C_out, H_out, W_out,
    sh, sw, ph, pw, dh, dw,
    CIN: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    BOH: tl.constexpr, BOW: tl.constexpr,
):
    pid_noc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)
    pid_n = pid_noc // C_out
    pid_oc = pid_noc % C_out

    oh0 = pid_oh * BOH
    ow0 = pid_ow * BOW

    xh = tl.arange(0, BOH)
    xw = tl.arange(0, BOW)

    ohv = oh0 + xh
    owv = ow0 + xw
    out_mask = (ohv < H_out)[:, None] & (owv < W_out)[None, :]

    acc = tl.zeros((BOH, BOW), dtype=tl.float64)

    wbase = pid_oc * (CIN * KH * KW)

    for ic in tl.static_range(CIN):
        x_ic_base = (pid_n * CIN + ic) * H * W
        for kh in tl.static_range(KH):
            ih0 = oh0 + kh * dh - ph
            for kw in tl.static_range(KW):
                iw0 = ow0 + kw * dw - pw
                wv = tl.load(w_ptr + wbase + ic * (KH * KW) + kh * KW + kw).to(tl.float64)
                rh = (ih0 + xh)[:, None]
                cw = (iw0 + xw)[None, :]
                m = (rh >= 0) & (rh < H) & (cw >= 0) & (cw < W)
                off = x_ic_base + rh * W + cw
                xv = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float64)
                acc += xv * wv

    bv = tl.load(b_ptr + pid_oc).to(tl.float64)
    acc = acc + bv
    acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(acc, 1.0)

    yoh = (oh0 + xh)[:, None]
    yow = (ow0 + xw)[None, :]
    yoff = ((pid_n * C_out + pid_oc) * H_out + yoh) * W_out + yow
    tl.store(y_ptr + yoff, acc.to(y_ptr.dtype.element_ty), mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        if isinstance(kernel_size, int):
            kh = kw = kernel_size
        else:
            kh, kw = kernel_size
        if isinstance(stride, int):
            sh = sw = stride
        else:
            sh, sw = stride
        if isinstance(padding, int):
            ph = pw = padding
        else:
            ph, pw = padding
        if isinstance(dilation, int):
            dh = dw = dilation
        else:
            dh, dw = dilation
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, (kh, kw), stride=(sh, sw),
            padding=(ph, pw), dilation=(dh, dw), bias=bias,
        )
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kh = kh
        self._kw = kw
        self._sh = sh
        self._sw = sw
        self._ph = ph
        self._pw = pw
        self._dh = dh
        self._dw = dw
        self._has_bias = bias

    def forward(self, x):
        N, C_in, H, W = x.shape
        C_out = self._out_channels
        kh, kw = self._kh, self._kw
        sh, sw = self._sh, self._sw
        ph, pw = self._ph, self._pw
        dh, dw = self._dh, self._dw

        H_out = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        W_out = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1

        y = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=x.dtype)

        w = self.conv2d.weight
        if self._has_bias:
            b = self.conv2d.bias
        else:
            b = torch.zeros((C_out,), device=x.device, dtype=x.dtype)

        BOH = 32
        BOW = 64
        grid = (N * C_out, triton.cdiv(H_out, BOH), triton.cdiv(W_out, BOW))

        _conv2d_clamp_kernel[grid](
            x, w, b, y,
            N, C_in, H, W, C_out, H_out, W_out,
            sh, sw, ph, pw, dh, dw,
            CIN=C_in, KH=kh, KW=kw,
            BOH=BOH, BOW=BOW,
        )
        return y
