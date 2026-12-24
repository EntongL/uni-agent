import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_maxpool_kernel(x_ptr, out_ptr, N, C, H, W,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # output spatial dims
    OH = H // 2
    OW = W // 2
    # each program handles one (n, c) plane, looping over output tiles
    plane = pid
    n = plane // C
    c = plane % C

    base = x_ptr + (n * C + c) * H * W
    out_base = out_ptr + (n * C + c) * OH * OW

    for oh in range(0, OH, BLOCK_H):
        for ow in range(0, OW, BLOCK_W):
            # input coords: 2*oh .. 2*oh+BLOCK_H*2-1
            ih = oh * 2 + tl.arange(0, BLOCK_H * 2)[:, None]
            iw = ow * 2 + tl.arange(0, BLOCK_W * 2)[None, :]
            mask_h = ih < H
            mask_w = iw < W
            mask = mask_h & mask_w
            vals = tl.load(base + ih * W + iw, mask=mask, other=0.0)
            vals = tl.maximum(vals - 0.5, 0.0) * 2.0
            # reshape to (BLOCK_H, 2, BLOCK_W, 2) and max over the 2x2
            vals = tl.reshape(vals, (BLOCK_H, 2, BLOCK_W, 2))
            pooled = tl.max(tl.max(vals, axis=1), axis=3)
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
        BLOCK_H = 8
        BLOCK_W = 8
        grid = (N * C,)
        _relu_maxpool_kernel[grid](x, out, N, C, H, W,
                                   BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
