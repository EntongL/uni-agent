import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_t_kernel(
    X, W, BIAS, OUT,
    nCI, nHI, nWI,
    nCO, nHO, nWO,
    KH, KW, stride, padH, padW,
    TW,
    HAS_CB: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr,
    KHT: tl.constexpr, KWT: tl.constexpr, CIT: tl.constexpr,
):
    oc = tl.program_id(0)
    n = tl.program_id(1)
    p2 = tl.program_id(2)
    th = p2 // TW
    tw = p2 % TW

    oh_base = th * BH
    ow_base = tw * BW

    oh = oh_base + tl.arange(0, BH)
    ow = ow_base + tl.arange(0, BW)
    oh_ok = oh < nHO
    ow_ok = ow < nWO

    x_base = X + n * (nCI * nHI * nWI)

    acc = tl.zeros((BH, BW), dtype=OUT.dtype.element_ty)

    for ic in tl.static_range(CIT):
        x_ci = x_base + ic * (nHI * nWI)
        for kh in tl.static_range(KHT):
            for kw in tl.static_range(KWT):
                wv = tl.load(W + ((ic * nCO) + oc) * (KHT * KWT) + kh * KWT + kw)
                numh = oh + padH - kh
                ih = numh // stride
                hmask = ((numh % stride) == 0) & (ih >= 0) & (ih < nHI) & oh_ok
                numw = ow + padW - kw
                iw = numw // stride
                wmask = ((numw % stride) == 0) & (iw >= 0) & (iw < nWI) & ow_ok
                mask = hmask[:, None] & wmask[None, :]
                off = x_ci + ih[:, None] * nWI + iw[None, :]
                xv = tl.load(off, mask=mask, other=0.0)
                acc += (wv * xv).to(OUT.dtype.element_ty)

    # self.bias[oc]
    bv = tl.load(BIAS + oc)
    # conv_transpose own bias[oc] if present, packed right after self.bias in BIAS buffer
    if HAS_CB:
        cbv = tl.load(BIAS + 2 * nCO + oc)
        bv = bv + cbv
    acc += bv

    out_off = OUT + ((n * nCO + oc) * nHO + oh[:, None]) * nWO + ow[None, :]
    omask = oh_ok[:, None] & ow_ok[None, :]
    tl.store(out_off, acc, mask=omask)


@triton.jit
def _isin_kernel(
    X, SET, EX,
    total_x, set_n,
    EBH: tl.constexpr, SBLK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * EBH
    offs = base + tl.arange(0, EBH)
    xmask = offs < total_x
    xv = tl.load(X + offs, mask=xmask, other=float('-inf'))

    sres = tl.zeros((EBH,), dtype=tl.int1)
    sbase = tl.arange(0, SBLK)
    for s0 in tl.range(0, set_n, SBLK):
        soff = s0 + sbase
        sv = tl.load(SET + soff, mask=soff < set_n, other=float('-inf'))
        eq = (xv[:, None] == sv[None, :])
        hit = tl.max(tl.where(eq, 1, 0), 1)
        sres = sres | (hit > 0)
    tl.store(EX + offs, sres, mask=xmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._out_channels = out_channels
        self._kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self._stride = stride if isinstance(stride, int) else stride[0]
        self._padding = padding if isinstance(padding, int) else padding[0]
        self._output_padding = output_padding if isinstance(output_padding, int) else output_padding[0]

    def forward(self, x):
        xw = x.contiguous()
        B, CI, HI, WI = xw.shape
        CO = self._out_channels
        KH = self._kernel_size
        KW = self._kernel_size
        stride = self._stride
        padH = self._padding
        padW = self._padding
        opad = self._output_padding
        HO = (HI - 1) * stride - 2 * padH + KH + opad
        WO = (WI - 1) * stride - 2 * padW + KW + opad

        Wt = self.conv_transpose.weight.detach().contiguous()  # (CI, CO, KH, KW)
        sbias = self.bias.detach().reshape(CO).contiguous()

        ct = self.conv_transpose
        has_cb = (ct.bias is not None)
        if has_cb:
            cbias = ct.bias.detach().reshape(CO).contiguous()
            biasbuf = torch.cat([sbias, cbias]).contiguous()
        else:
            biasbuf = sbias.contiguous()

        dev = xw.device
        out = torch.empty((B, CO, HO, WO), device=dev, dtype=xw.dtype)

        BH = 32
        BW = 32
        TH = triton.cdiv(HO, BH)
        TW = triton.cdiv(WO, BW)
        _conv_t_kernel[(CO, B, TH * TW)](
            xw, Wt, biasbuf, out,
            CI, HI, WI,
            CO, HO, WO,
            KH, KW, stride, padH, padW,
            TW,
            HAS_CB=has_cb,
            BH=BH, BW=BW,
            KHT=KH, KWT=KW, CIT=CI,
        )

        setv = self.bias.detach().reshape(-1).contiguous()
        set_n = setv.numel()
        total_x = xw.numel()
        exists = torch.empty((B, CI, HI, WI), device=dev, dtype=torch.bool)
        EBH = 128
        grid_x = (triton.cdiv(total_x, EBH),)
        SBLK = max(16, triton.next_power_of_2(set_n))
        SBLK = min(SBLK, 1024)
        _isin_kernel[grid_x](
            xw, setv, exists,
            total_x, set_n,
            EBH=EBH, SBLK=SBLK,
        )
        return out, exists
