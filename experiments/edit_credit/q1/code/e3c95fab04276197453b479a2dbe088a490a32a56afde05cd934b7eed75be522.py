import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_clamp_kernel(
    X, W, B, Y,
    N, C, H, Wd, Ho, Wo,          # input N,C,H,Wd and output H,Wo spatial
    KH, KW,                       # kernel spatial sizes (kh, kw)
    SH, SW, PH, PW, DH, DW,       # stride, pad, dilation
    GROUPS,
    OC,                           # out channels
    BLOCK_M: tl.constexpr,        # tile over out-channel
    BLOCK_N: tl.constexpr,        # tile over spatial (per-row)
    BLOCK_K: tl.constexpr,        # tile over reduction (c*kh*kw)
):
    pid_m = tl.program_id(0)      # out-channel tile index
    pid_n = tl.program_id(1)      # (n * Ho + oh) spatial-row index tile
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

    # input row: ih such that oh*SH - PH + ih*KH*DH == oh  -> ih from (oh*SH - PH)/... iterate
    # For each output oh, input rows: in_h = oh*SH - PH + ih*KH*DH for ih in [0,KH)
    in_h_base = oh * SH - PH
    in_w_base = wo_offs.to(tl.int32) * SW - PW   # per-column base (vector)

    # iterate over reduction dim: c in [0,C), ih in [0,KH), iw in [0,KW)
    # We'll loop with a single flattened index handled in BLOCK_K tiles.
    # Simpler: nested loops over c, ih, iw with vectorized wo.
    for c in range(0, C):
        for ih in tl.static_range(KH):
            ih_in = in_h_base + ih * DH
            # guard ih_in in [0,H)
            ih_ok = (ih_in >= 0) & (ih_in < H)
            if ih_ok:
                for iw in tl.static_range(KW):
                    iw_in = in_w_base + iw * DW
                    # per-column mask
                    col_ok = (iw_in >= 0) & (iw_in < Wd) & wo_mask
                    # load X[n, c, ih_in, iw_in] for each wo col
                    x_ptrs = X + n * C * H * Wd + c * H * Wd + ih_in * Wd + iw_in
                    xv = tl.load(x_ptrs, mask=col_ok, other=0.0)
                    # load W[oc, c, ih, iw] for each oc
                    w_ptrs = W + (oc_offs[:, None]) * (C * KH * KW) + c * (KH * KW) + ih * KW + iw
                    wv = tl.load(w_ptrs, mask=oc_mask[:, None], other=0.0)
                    # outer product accumulate
                    acc += tl.where(col_ok[None, :], xv[None, :], 0.0) * wv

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
            N, C, H, Wd, Ho, Wo,
            KH, KW,
            SH, SW, PH, PW, DH, DW,
            1,
            OC,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=1,
        )
        return y
