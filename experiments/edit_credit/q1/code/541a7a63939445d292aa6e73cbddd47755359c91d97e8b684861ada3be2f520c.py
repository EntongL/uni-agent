import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_clamp_kernel(
    X, W, B, Y,
    N, H, Wd, Ho, Wo,             # input N,H,Wd and output Ho,Wo spatial
    C: tl.constexpr,
    SH: tl.constexpr, SW: tl.constexpr,
    PH: tl.constexpr, PW: tl.constexpr,
    DH: tl.constexpr, DW: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr,
    OC,                           # out channels (runtime)
    BLOCK_M: tl.constexpr,        # tile over out-channel
    BLOCK_N: tl.constexpr,        # tile over spatial (per-row)
):
    pid_m = tl.program_id(0)      # out-channel tile index
    pid_n = tl.program_id(1)      # (n * Ho + oh) spatial-row index
    pid_k = tl.program_id(2)      # spatial-column block index (wo tile)

    # out-channel base for this program
    oc0 = pid_m * BLOCK_M
    oc_offs = oc0 + tl.arange(0, BLOCK_M)

    # spatial row: each pid_n covers one (n, oh) pair
    n = pid_n // Ho
    oh = pid_n % Ho

    # spatial col tile
    wo0 = pid_k * BLOCK_N
    wo_offs = wo0 + tl.arange(0, BLOCK_N)

    # valid output mask
    oc_mask = oc_offs < OC
    wo_mask = wo_offs < Wo

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    # input row base for this oh (scalar)
    in_h_base = oh * SH - PH
    # per-column input w base (vector over wo_offs)
    in_w_base = wo_offs * SW - PW

    for c in tl.static_range(C):
        for ih in tl.static_range(KH):
            ih_in = in_h_base + ih * DH
            ih_ok = (ih_in >= 0) & (ih_in < H)
            for iw in tl.static_range(KW):
                iw_in = in_w_base + iw * DW
                col_ok = ih_ok & (iw_in >= 0) & (iw_in < Wd) & wo_mask
                # load X[n, c, ih_in, iw_in] for each wo col  -> shape (BLOCK_N,)
                x_ptrs = X + n * C * H * Wd + c * H * Wd + ih_in * Wd + iw_in
                xv = tl.load(x_ptrs, mask=col_ok, other=0.0)
                # load W[oc, c, ih, iw] for each oc -> shape (BLOCK_M,)
                w_ptrs = W + oc_offs * (C * KH * KW) + c * (KH * KW) + ih * KW + iw
                wv = tl.load(w_ptrs, mask=oc_mask, other=0.0)
                # outer product: (BLOCK_M,1)*(1,BLOCK_N)
                acc += wv[:, None] * xv[None, :]

    # add bias
    b_ptrs = B + oc_offs
    bv = tl.load(b_ptrs, mask=oc_mask, other=0.0)
    acc += bv[:, None]

    # clamp
    acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(acc, 1.0)

    # store Y[n, oc, oh, wo]
    y_ptrs = Y + n * OC * Ho * Wo + oc_offs[:, None] * (Ho * Wo) + oh * Wo + wo_offs[None, :]
    tl.store(y_ptrs, acc, mask=oc_mask[:, None] & wo_mask[None, :])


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
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def forward(self, x):
        N, C, H, Wd = x.shape
        OC = self.out_channels
        KH, KW = self.kh, self.kw
        SH, SW = self.sh, self.sw
        PH, PW = self.ph, self.pw
        DH, DW = self.dh, self.dw
        Ho = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        Wo = (Wd + 2 * PW - DW * (KW - 1) - 1) // SW + 1

        weight = self.conv2d.weight
        bias = self.conv2d.bias if self.has_bias else weight.new_zeros(OC)

        x = x.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()

        y = torch.empty((N, OC, Ho, Wo), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(OC, BLOCK_M), N * Ho, triton.cdiv(Wo, BLOCK_N))
        _conv2d_clamp_kernel[grid](
            x, weight, bias, y,
            N, H, Wd, Ho, Wo,
            C=C,
            SH=SH, SW=SW, PH=PH, PW=PW, DH=DH, DW=DW,
            KH=KH, KW=KW,
            OC,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return y
