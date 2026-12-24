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
    KH, KW, SH, SW,     # kernel / stride
    PH, PW,              # padding
    OH, OW,              # output spatial dims
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one (n, c, oh) row and tiles over OW.
    ow = tl.program_id(1)
    n = pid // (C * OH)
    rem = pid % (C * OH)
    c = rem // OH
    oh = rem % OH

    h0 = oh * SH - PH
    w0 = ow * SW - PW

    # gather 2x2 (KH x KW) values, masking out-of-bounds with -inf
    acc = tl.full([1], float('-inf'), dtype=tl.float32)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            h = h0 + kh
            w = w0 + kw
            mask = (h >= 0) & (h < H) & (w >= 0) & (w < W)
            ptr = X + ((n * C + c) * H + h) * W + w
            val = tl.load(ptr, mask=mask, other=float('-inf'))
            acc = tl.maximum(acc, val)
    tl.store(Y + (n * C + c) * OW + ow, acc)


@triton.jit
def _conv2d_kernel(
    X, W, B, Y,
    N, C, H, Wd,         # input dims (Wd = width to avoid clash)
    OC,                 # out channels
    K,                  # conv kernel size (3)
    P,                  # padding (1)
    BLOCK: tl.constexpr,
):
    # Grid: (N*OH*OW, OC) -> but we tile OC. Simpler: one program per (n, oh, ow, oc-tile)
    pid = tl.program_id(0)
    n = pid // (H * Wd)
    rem = pid % (H * Wd)
    oh = rem // Wd
    ow = rem % Wd

    oc0 = tl.program_id(1) * BLOCK
    oc = oc0 + tl.arange(0, BLOCK)
    oc_mask = oc < OC

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for ic in range(C):
        for kh in range(K):
            for kw in range(K):
                h = oh + kh - P
                w = ow + kw - P
                hmask = (h >= 0) & (h < H)
                wmask = (w >= 0) & (w < Wd)
                # input scalar at (n, ic, h, w)
                iptr = X + ((n * C + ic) * H + h) * Wd + w
                xval = tl.load(iptr, mask=hmask & wmask, other=0.0)
                # weights: W[oc, ic, kh, kw]
                wptr = W + ((oc * C + ic) * K + kh) * K + kw
                wval = tl.load(wptr, mask=oc_mask, other=0.0)
                acc += xval * wval
    # add bias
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
        # conv weights: nn.Conv2d default init
        self.conv_weight = nn.Parameter(torch.empty(out_channels, in_channels, self.conv_k, self.conv_k))
        self.conv_bias = nn.Parameter(torch.zeros(out_channels))
        self._init_conv()

    def _init_conv(self):
        # mimic nn.Conv2d kaiming_uniform_ with a=0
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

        # --- MaxPool2d ---
        pool = torch.empty(N, C, OH, OW, device=device, dtype=torch.float32)
        grid_pool = (N * C * OH, OW)
        _maxpool2d_kernel[grid_pool](
            x, pool, N, C, H, W, KH, KW, SH, SW, PH, PW, OH, OW,
            BLOCK=1, num_warps=1,
        )

        # --- isinf -> float ---
        inf_mask = torch.isinf(pool)
        isinf = inf_mask.to(torch.float32)

        # --- Conv2d 3x3 padding=1 ---
        out = torch.empty(N, self.out_channels, OH, OW, device=device, dtype=torch.float32)
        BLOCK = 32
        grid_conv = (N * OH * OW, triton.cdiv(self.out_channels, BLOCK))
        _conv2d_kernel[grid_conv](
            isinf, self.conv_weight, self.conv_bias, out,
            N, C, OH, OW, self.out_channels, self.conv_k, self.conv_p,
            BLOCK=BLOCK, num_warps=4,
        )
        return out
