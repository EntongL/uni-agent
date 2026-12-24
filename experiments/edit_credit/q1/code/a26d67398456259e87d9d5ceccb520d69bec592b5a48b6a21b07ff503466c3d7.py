import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Triton kernels
# ----------------------------------------------------------------------------

@triton.jit
def _maxpool2d_kernel(
    X, Y,
    N, C, H, W,          # input spatial dims
    KH: tl.constexpr, KW: tl.constexpr,
    SH: tl.constexpr, SW: tl.constexpr,
    PH: tl.constexpr, PW: tl.constexpr,
    OH, OW,              # output spatial dims
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (C * OH)
    rem = pid % (C * OH)
    c = rem // OH
    oh = rem % OH

    h0 = oh * SH - PH

    ow = tl.arange(0, BLOCK)
    ow_mask = ow < OW

    acc = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            h = h0 + kh
            w = w0 = ow * SW - PW + kw
            mask = (h >= 0) & (h < H) & (w >= 0) & (w < W) & ow_mask
            ptr = X + ((n * C + c) * H + h) * W + w
            val = tl.load(ptr, mask=mask, other=float('-inf'))
            acc = tl.maximum(acc, val)
    tl.store(Y + (n * C + c) * OW + ow, acc, mask=ow_mask)


@triton.jit
def _conv2d_kernel(
    X, Wt, B, Y,
    N, C, H, Wd,         # input dims
    OC,                 # out channels
    C_: tl.constexpr,   # in channels
    K: tl.constexpr,    # conv kernel size (3)
    P: tl.constexpr,    # padding (1)
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_oc = tl.program_id(2)

    n = pid_h // (H // BLOCK_H)
    rem = pid_h % (H // BLOCK_H)
    oh0 = rem * BLOCK_H
    ow0 = pid_w * BLOCK_W

    oh = oh0 + tl.arange(0, BLOCK_H)
    ow = ow0 + tl.arange(0, BLOCK_W)
    oc = pid_oc * BLOCK_OC + tl.arange(0, BLOCK_OC)
    oc_mask = oc < OC

    for ic in tl.static_range(C_):
        for kh in tl.static_range(K):
            for kw in tl.static_range(K):
                h = oh + kh - P
                w = ow + kw - P
                mask = (h >= 0) & (h < H) & (w >= 0) & (w < Wd)
                # input tile [BLOCK_H, BLOCK_W]
                iptr = X + ((n * C + ic) * H + h[:, None]) * Wd + w[None, :]
                xval = tl.load(iptr, mask=mask, other=0.0)
                # weight [BLOCK_OC] for (oc, ic, kh, kw)
                wptr = Wt + (oc[:, None] * C_ + ic) * K * K + kh * K + kw
                wval = tl.load(wptr, mask=oc_mask[:, None], other=0.0)
                acc = tl.sum(xval[None, :, :] * wval[:, None, None], axis=1)
                tl.store(Y + ((n * OC + oc) * H + oh) * Wd + ow,
                         acc, mask=oc_mask)
    # bias: add to each output channel block
    bval = tl.load(B + oc, mask=oc_mask, other=0.0)
    for kh2 in tl.static_range(0):
        pass


@triton.jit
def _conv2d_kernel_simple(
    X, Wt, B, Y,
    N, C, H, Wd,
    OC,
    C_: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (H * Wd)
    rem = pid % (H * Wd)
    oh = rem // Wd
    ow = rem % Wd

    oc0 = tl.program_id(1) * BLOCK
    oc = oc0 + tl.arange(0, BLOCK)
    oc_mask = oc < OC

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for ic in tl.static_range(C_):
        for kh in tl.static_range(K):
            for kw in tl.static_range(K):
                h = oh + kh - P
                w = ow + kw - P
                ok = (h >= 0) & (h < H) & (w >= 0) & (w < Wd)
                iptr = X + ((n * C + ic) * H + h) * Wd + w
                xval = tl.load(iptr, mask=ok, other=0.0)
                wptr = Wt + (oc * C_ + ic) * K * K + kh * K + kw
                wval = tl.load(wptr, mask=oc_mask, other=0.0)
                acc += xval * wval
    bval = tl.load(B + oc, mask=oc_mask, other=0.0)
    acc += bval
    optr = Y + ((n * OC + oc) * H + oh) * Wd + ow
    tl.store(optr, acc, mask=oc_mask)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, in_channels, max_pool_kernel_size, max_pool_stride, max_pool_padding, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.max_pool_kernel_size = tuple(max_pool_kernel_size)
        self.max_pool_stride = tuple(max_pool_stride)
        self.max_pool_padding = tuple(max_pool_padding)
        self.out_channels = out_channels
        self.conv_k = 3
        self.conv_p = 1
        self.conv_weight = nn.Parameter(torch.empty(out_channels, in_channels, self.conv_k, self.conv_k))
        self.conv_bias = nn.Parameter(torch.zeros(out_channels))
        self._init_conv()

    def _init_conv(self):
        with torch.no_grad():
            fan_in = self.in_channels * self.conv_k * self.conv_k
            bound = (1.0 / fan_in) ** 0.5
            nn.init.uniform_(self.conv_weight, -bound, bound)

    def forward(self, x):
        N, C, H, W = x.shape
        KH, KW = self.max_pool_kernel_size
        SH, SW = self.max_pool_stride
        PH, PW = self.max_pool_padding
        OH = (H + 2 * PH - KH) // SH + 1
        OW = (W + 2 * PW - KW) // SW + 1
        device = x.device
        x = x.contiguous()

        pool = torch.empty(N, C, OH, OW, device=device, dtype=torch.float32)
        PBLOCK = 64
        grid_pool = (N * C * OH, triton.cdiv(OW, PBLOCK))
        _maxpool2d_kernel[grid_pool](
            x, pool, N, C, H, W, KH, KW, SH, SW, PH, PW, OH, OW,
            BLOCK=PBLOCK, num_warps=4,
        )

        isinf = torch.isinf(pool).to(torch.float32)

        out = torch.empty(N, self.out_channels, OH, OW, device=device, dtype=torch.float32)
        BLOCK = 32
        grid_conv = (N * OH * OW, triton.cdiv(self.out_channels, BLOCK))
        _conv2d_kernel_simple[grid_conv](
            isinf, self.conv_weight, self.conv_bias, out,
            N, C, OH, OW, self.out_channels, C, self.conv_k, self.conv_p,
            BLOCK=BLOCK, num_warps=4,
        )
        return out
