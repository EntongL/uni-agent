import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_isinf_conv_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C, H, W, O,
    Hout, Wout,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    # Fused: MaxPool2d(k=2,s=2,p=0) -> isinf -> Conv2d(k=3,p=1)
    # Each output pixel (h,w) of the conv depends on the 3x3 isinf block of
    # pooled pixels covering h-1..h+1, w-1..w+1, which in turn depends on the
    # 2x2 input block at (2*ph, 2*pw). We therefore gather the needed 2x2 input
    # tiles directly and never materialise the pooled tensor.
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = tl.program_id(2)

    hs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ws = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    os = tl.arange(0, BLOCK_O)

    mask_h = hs < H
    mask_w = ws < W
    mask_o = os < O

    acc = tl.zeros((BLOCK_O, BLOCK_H, BLOCK_W), dtype=tl.float32)

    for c in tl.static_range(0, C):
        for kh in tl.static_range(0, 3):
            for kw in tl.static_range(0, 3):
                # pooled indices for this 3x3 tap
                ph = hs + (kh - 1)
                pw = ws + (kw - 1)
                # input 2x2 window start
                ih0 = ph * 2
                iw0 = pw * 2
                dh = tl.arange(0, 2)
                dw = tl.arange(0, 2)
                # full input coords: (2, BLOCK_H, 2, BLOCK_W)
                ih = ih0[None, :, None, None] + dh[:, None, None, None]
                iw = iw0[None, None, :, None] + dw[None, None, None, :]
                m = (mask_h[None, :, None, None] & (ih >= 0) & (ih < H)) & \
                    (mask_w[None, None, :, None] & (iw >= 0) & (iw < W))
                x_base = x_ptr + b * C * H * W + c * H * W
                xv = tl.load(x_base + ih * W + iw, mask=m, other=0.0)
                # max over the 2x2 window -> (BLOCK_H, BLOCK_W)
                pm = tl.max(tl.max(xv, axis=0), axis=2)
                # isinf -> 1.0 / 0.0
                inf = float("inf")
                isinf = (pm == inf) | (pm == -inf)
                xv = isinf.to(tl.float32)
                # conv weight for this tap, over output channels
                w_base = w_ptr + c * 9 + kh * 3 + kw
                wv = tl.load(w_base + os, mask=mask_o, other=0.0)
                acc += xv[None, :, :] * wv[:, None, None]

    bv = tl.load(b_ptr + os, mask=mask_o, other=0.0)
    acc += bv[:, None, None]

    out_base = out_ptr + b * O * H * W
    oo = os[:, None, None] * H * W + hs[None, :, None] * W + ws[None, None, :]
    tl.store(out_base + oo, acc,
             mask=mask_o[:, None, None] & mask_h[None, :, None] & mask_w[None, None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, max_pool_kernel_size, max_pool_stride, max_pool_padding, out_channels):
        super().__init__()
        self.max_pool = nn.MaxPool2d(kernel_size=max_pool_kernel_size, stride=max_pool_stride, padding=max_pool_padding)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        B, C, H, W = x.shape
        O = self.out_channels
        Hout = H // 2
        Wout = W // 2

        out = torch.empty((B, O, H, W), device=x.device, dtype=torch.float32)

        BLOCK_H = 8
        BLOCK_W = 8
        BLOCK_O = 64
        grid = (H // BLOCK_H, W // BLOCK_W, B)
        _maxpool_isinf_conv_kernel[grid](
            x, self.conv.weight, self.conv.bias, out,
            B, C, H, W, O, Hout, Wout,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_O=BLOCK_O, num_warps=8,
        )
        return out
