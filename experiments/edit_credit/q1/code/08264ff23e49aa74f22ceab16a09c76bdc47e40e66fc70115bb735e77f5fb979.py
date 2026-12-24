import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Fused Triton kernel: MaxPool2d -> isinf -> Conv2d
#
# For each output position (n, oc, oh, ow):
#   1. Compute the 2x2 max-pool over the pooled window for every input channel.
#   2. Convert each pooled value to a float indicator of "is inf".
#   3. Accumulate the 3x3 convolution over the indicator feature map.
# All three stages live in a single kernel launch.
# ----------------------------------------------------------------------------

@triton.jit
def _fused_maxpool_isinf_conv(
    X, Wt, B, Y,
    N, C, H, W,
    KH: tl.constexpr, KW: tl.constexpr,
    SH: tl.constexpr, SW: tl.constexpr,
    PH: tl.constexpr, PW: tl.constexpr,
    OH, OW,
    OC,
    C_: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Grid dim 0: N * OH * OW  (<= 65535).  Grid dim 1: OC / BLOCK.
    pid = tl.program_id(0)
    nsp = tl.program_id(1)
    num_nsp = tl.num_programs(0)

    oc0 = nsp * BLOCK
    oc = oc0 + tl.arange(0, BLOCK)
    oc_mask = oc < OC

    total = N * OH * OW
    for idx in range(pid, total, num_nsp):
        n = idx // (OH * OW)
        rem = idx % (OH * OW)
        oh = rem // OW
        ow = rem % OW

        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for ic in tl.static_range(C_):
            # --- max-pool over the KH x KW window for this input channel ---
            ph0 = oh * SH - PH
            pw0 = ow * SW - PW
            pool = tl.full([1], float('-inf'), dtype=tl.float32)
            for kh in tl.static_range(KH):
                for kw in tl.static_range(KW):
                    h = ph0 + kh
                    w = pw0 + kw
                    m = (h >= 0) & (h < H) & (w >= 0) & (w < W)
                    val = tl.load(X + ((n * C_ + ic) * H + h) * W + w, mask=m, other=float('-inf'))
                    pool = tl.maximum(pool, val)
            # --- isinf: 1.0 if the pooled value is infinite, else 0.0 ---
            ind = tl.where(tl.abs(pool) == float('inf'), 1.0, 0.0)
            # --- accumulate the 3x3 convolution over the indicator map ---
            for kh in tl.static_range(K):
                for kw in tl.static_range(K):
                    h = oh + kh - P
                    w = ow + kw - P
                    ok = (h >= 0) & (h < OH) & (w >= 0) & (w < OW)
                    wval = tl.load(Wt + (oc * C_ + ic) * K * K + kh * K + kw, mask=oc_mask, other=0.0)
                    acc += ind * wval
        bval = tl.load(B + oc, mask=oc_mask, other=0.0)
        acc += bval
        optr = Y + ((n * OC + oc) * OH + oh) * OW + ow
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
        # Reuse the reference Conv2d module so weights/bias match exactly.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        N, C, H, W = x.shape
        KH, KW = self.max_pool_kernel_size
        SH, SW = self.max_pool_stride
        PH, PW = self.max_pool_padding
        OH = (H + 2 * PH - KH) // SH + 1
        OW = (W + 2 * PW - KW) // SW + 1
        device = x.device
        x = x.contiguous()

        out = torch.empty(N, self.out_channels, OH, OW, device=device, dtype=torch.float32)

        BLOCK = 32
        num_oc_blocks = triton.cdiv(self.out_channels, BLOCK)
        total = N * OH * OW
        grid_dim0 = 256 if total > 256 else total
        grid = (grid_dim0, num_oc_blocks)
        _fused_maxpool_isinf_conv[grid](
            x, self.conv.weight, self.conv.bias, out,
            N, C, H, W, KH, KW, SH, SW, PH, PW, OH, OW,
            self.out_channels, C, 3, 1,
            BLOCK=BLOCK, num_warps=4,
        )
        return out
