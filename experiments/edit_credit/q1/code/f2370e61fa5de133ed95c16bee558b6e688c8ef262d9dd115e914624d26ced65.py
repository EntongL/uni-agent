import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(
    x_ptr, w_ptr, out_ptr,
    B, Ko, Hi, Wi, Ho, Wo,
    nht, nwt,
    stride, pad,
    Ci: tl.constexpr, ks: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_hw = tl.program_id(2)
    pid_h = pid_hw // nwt
    pid_w = pid_hw % nwt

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
                qh = num_h // stride
                qw = num_w // stride
                div_ok = (num_h % stride == 0) & (num_w % stride == 0)
                inb = (qh >= 0) & (qh < Hi) & (qw >= 0) & (qw < Wi) & div_ok
                xbase = x_ptr + ((pid_b * Ci + ic) * Hi + qh) * Wi + qw
                xv = tl.load(xbase, mask=inb, other=0.0)
                acc += xv * wv

    obase = out_ptr + ((pid_b * Ko + pid_oc) * Ho + ohm) * Wo + owm
    mask = (oh < Ho)[:, None] & (ow < Wo)[None, :]
    tl.store(obase, acc, mask=mask)


@triton.jit
def _bias_cumsum_kernel(
    out_ptr, bias_ptr, cbias_ptr, res_ptr,
    Ko, HoW,
    ntile,
    HAS_CB: tl.constexpr,
    KOBLK: tl.constexpr,
    HW_TILE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    hw0 = pid_t * HW_TILE
    hw = hw0 + tl.arange(0, HW_TILE)
    oc = tl.arange(0, KOBLK)

    oc2 = oc[:, None]
    hw2 = hw[None, :]
    hwm = (hw < HoW)[None, :]
    ocm = (oc < Ko)[:, None]
    mask = ocm & hwm

    base = out_ptr + (pid_b * Ko + oc2) * HoW + hw2
    v = tl.load(base, mask=mask, other=0.0)
    bv = tl.load(bias_ptr + oc, mask=oc < Ko, other=0.0)
    v = v + bv[:, None]
    if HAS_CB:
        cbv = tl.load(cbias_ptr + oc, mask=oc < Ko, other=0.0)
        v = v + cbv[:, None]
    v = tl.cumsum(v, 0)
    tl.store(res_ptr + (pid_b * Ko + oc2) * HoW + hw2, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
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
        HoW = Ho * Wo

        x = x.contiguous()
        # conv_transpose.weight has shape [Ci, Ko, ks, ks] (in, out, kH, kW)
        w = self.conv_transpose.weight
        has_cb = self.conv_transpose.bias is not None
        cbias = self.conv_transpose.bias if has_cb else w

        out = torch.empty((B, Ko, Ho, Wo), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16
        nht = triton.cdiv(Ho, BLOCK_H)
        nwt = triton.cdiv(Wo, BLOCK_W)
        grid = (B, Ko, nht * nwt)
        _convT_kernel[grid](
            x, w, out, B, Ko, Hi, Wi, Ho, Wo, nht, nwt,
            stride, pad,
            Ci=Ci, ks=ks,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        res = torch.empty((B, Ko, Ho, Wo), device=x.device, dtype=x.dtype)
        KOBLK = triton.next_power_of_2(Ko)
        # Keep total program count (B * ntile) <= 65535 on Ascend.
        # Choose HW_TILE so that B * cdiv(HoW, HW_TILE) stays small.
        HW_TILE = 1
        ntile = triton.cdiv(HoW, HW_TILE)
        while B * ntile > 60000 and HW_TILE < HoW:
            HW_TILE *= 2
            ntile = triton.cdiv(HoW, HW_TILE)
        grid2 = (B, ntile)
        _bias_cumsum_kernel[grid2](
            out, self.bias, cbias, res, Ko, HoW, ntile,
            HAS_CB=has_cb, KOBLK=KOBLK, HW_TILE=HW_TILE,
        )
        return res
