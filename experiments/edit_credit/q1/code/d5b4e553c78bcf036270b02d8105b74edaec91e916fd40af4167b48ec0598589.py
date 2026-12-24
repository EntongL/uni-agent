import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, B, C, H, W,
                       BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                       B_CONST: tl.constexpr, C_CONST: tl.constexpr):
    # out[w, c] = sum_b ( max_h x[b, c, h, w] )
    i = tl.program_id(0)  # w tile index
    j = tl.program_id(1)  # c index
    offs_b = tl.arange(0, B_CONST)
    offs_h = tl.arange(0, BLOCK_H)
    w = i * BLOCK_W + tl.arange(0, BLOCK_W)
    c = j
    mask_w = w < W
    # load [B, BLOCK_H, BLOCK_W]: x[b, c, h, w]
    ptr = (offs_b[:, None, None] * C + c) * H * W \
        + offs_h[None, :, None] * W + w[None, None, :]
    mask = (offs_h[:, None] < H) & mask_w[None, :]
    tile = tl.load(X + ptr, mask=mask[None, :, :], other=float('-inf'))
    # max over H (axis 1) -> [B, BLOCK_W], then sum over B (axis 0) -> [BLOCK_W]
    res = tl.sum(tl.max(tile, axis=1), axis=0)
    # store out[w, c]; out shape [W, C]
    tl.store(Out + w * C + c, res, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((W, C), device=x.device, dtype=torch.float32)
        BLOCK_H = 128
        BLOCK_W = 32
        grid = (W // BLOCK_W, C)
        _max_einsum_kernel[grid](
            x, out, B, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, B_CONST=B, C_CONST=C,
        )
        return out
