import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(
    x_ptr, w_ptr, out_ptr,
    B, Ci, Ko, Hi, Wi, Ho, Wo,
    ks, stride, pad,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W
    oh = h0 + tl.arange(0, BLOCK_H)
    ow = w0 + tl.arange(0, BLOCK_W)
    ohm = oh[:, None]
    owm = ow[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    for ic in tl.static_range(Ci):
        for kh in tl.static_range(ks):
            for kw in tl.static_range(ks):
                wv = tl.load(w_ptr + (ic * Ko + pid_oc) * ks * ks + kh * ks + kw)
                num_h = ohm + pad - kh
                num_w = owm + pad - kw
                # need num divisible by stride and quotient in [0,Hi)/[0,Wi)
                qh = num_h // stride
                qw = num_w // stride
                div_ok = (num_h % stride == 0) & (num_w % stride == 0)
                inb = (qh >= 0) & (qh < Hi) & (qw >= 0) & (qw < Wi) & div_ok
                xbase = x_ptr + ((pid_b * Ci + ic) * Hi + qh) * Wi + qw
                xv = tl.load(xbase, mask=inb, other=0.0)
                acc += xv * wv

    obase = out_ptr + ((pid_b * Ko + pid_oc) * Ho + oh) * Wo + ow
    mask = (oh < Ho)[:, None] & (ow < Wo)[None, :]
    tl.store(obase, acc, mask=mask)


@triton.jit
def _bias_cumsum_kernel(
    out_ptr, bias_ptr, res_ptr,
    Ko, Ho, Wo,
):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)
    # linear hw index over Ho*Wo
    HoW = Ho * Wo
    oh = pid_hw // Wo
    ow = pid_hw % Wo

    oc = tl.arange(0, 16)
    mask = oc < Ko
    base = out_ptr + (pid_b * Ko + oc) * HoW + pid_hw
    v = tl.load(base, mask=mask, other=0.0)
    bv = tl.load(bias_ptr + oc, mask=mask, other=0.0)
    v = v + bv
    v = tl.cumsum(v, 0)
    tl.store(res_ptr + (pid_b * Ko + oc) * HoW + pid_hw, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        # weight: ConvTranspose2d param shape [in, out, kH, kW]
        self.weight = nn.Parameter(
            torch.empty(in_channels, out_channels, kernel_size, kernel_size)
        )
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, Ci, Hi, Wi = x.shape
        Ci = self.in_channels
        Ko = self.out_channels
        ks = self.kernel_size
        stride = self.stride
        pad = self.padding
        op = self.output_padding
        Ho = (Hi - 1) * stride - 2 * pad + ks + op
        Wo = (Wi - 1) * stride - 2 * pad + ks + op

        x = x.contiguous()
        w = self.weight.contiguous()
        out = torch.empty((B, Ko, Ho, Wo), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 8
        grid = (B, Ko, triton.cdiv(Ho, BLOCK_H), triton.cdiv(Wo, BLOCK_W))
        _convT_kernel[grid](
            x, w, out, B, Ci, Ko, Hi, Wi, Ho, Wo, ks, stride, pad,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        res = torch.empty((B, Ko, Ho, Wo), device=x.device, dtype=x.dtype)
        grid2 = (B, Ho * Wo)
        _bias_cumsum_kernel[grid2](out, self.bias, res, Ko, Ho, Wo)
        return res
