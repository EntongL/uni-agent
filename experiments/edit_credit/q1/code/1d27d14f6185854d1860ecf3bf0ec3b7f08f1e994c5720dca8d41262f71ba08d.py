import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(x_ptr, out_ptr,
                     B, C, H, W,
                     BLOCK_W: tl.constexpr,
                     BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * H * (W // 2)

    wv = tl.arange(0, BLOCK_W)
    w_mask = wv < (W // 2)

    for idx in tl.range(pid, total, nprog):
        # idx -> (b, h, w)
        w = idx % (W // 2)
        bh = idx // (W // 2)
        h = bh % H
        b = bh // H

        half_w = W // 2
        # x layout: [B, C, H, W]; element (b,c,h,w) at b*C*H*W + c*H*W + h*W + w
        base = x_ptr + b * C * H * W + h * W + w

        acc = tl.full((BLOCK_W,), float("-inf"), dtype=tl.float32)
        for c0 in tl.range(0, C, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            c_mask = c < C
            x1 = tl.load(base + c[:, None] * H * W + wv[None, :],
                         mask=c_mask[:, None] & w_mask[None, :], other=0.0)
            x2 = tl.load(base + c[:, None] * H * W + half_w + wv[None, :],
                         mask=c_mask[:, None] & w_mask[None, :], other=0.0)
            val = x1 * tl.sigmoid(x2)
            acc = tl.maximum(acc, tl.max(val, axis=0))

        # out layout: [B, H, W//2]; element (b,h,w) at b*H*(W//2) + h*(W//2) + w
        out = out_ptr + b * H * (W // 2) + h * (W // 2) + w
        tl.store(out + wv, acc, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, H, W // 2), device=x.device, dtype=x.dtype)
        BLOCK_W = 128
        BLOCK_C = 16
        grid = (256,)
        _glu_amax_kernel[grid](x, out, B, C, H, W,
                               BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C)
        return out
