import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_maxpool_kernel(x_ptr, out_ptr, N, C, H, W,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    OH = H // 2
    OW = W // 2
    plane = pid
    n = plane // C
    c = plane % C

    base = x_ptr + (n * C + c) * H * W
    out_base = out_ptr + (n * C + c) * OH * OW

    for oh in range(0, OH, BLOCK_H):
        for ow in range(0, OW, BLOCK_W):
            # top-left corner of each 2x2 window
            ih = oh * 2 + tl.arange(0, BLOCK_H)[:, None]
            iw = ow * 2 + tl.arange(0, BLOCK_W)[None, :]
            mask_h = (ih + 1) < H
            mask_w = (iw + 1) < W
            mask = mask_h & mask_w
            v00 = tl.load(base + ih * W + iw, mask=mask, other=float('-inf'))
            v01 = tl.load(base + ih * W + (iw + 1), mask=mask, other=float('-inf'))
            v10 = tl.load(base + (ih + 1) * W + iw, mask=mask, other=float('-inf'))
            v11 = tl.load(base + (ih + 1) * W + (iw + 1), mask=mask, other=float('-inf'))
            pooled = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
            pooled = tl.maximum((pooled - 0.5) * 2.0, 0.0)
            ooh = oh + tl.arange(0, BLOCK_H)[:, None]
            oow = ow + tl.arange(0, BLOCK_W)[None, :]
            omask = (ooh < OH) & (oow < OW)
            tl.store(out_base + ooh * OW + oow, pooled, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 2, W // 2), dtype=x.dtype, device=x.device)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (N * C,)
        _relu_maxpool_kernel[grid](x, out, N, C, H, W,
                                   BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return [out]
