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
    offs_w = i * BLOCK_W + tl.arange(0, BLOCK_W)
    c = j
    mask_w = offs_w < W
    base = (offs_b[:, None] * C + c) * W + offs_w[None, :]
    # accumulate max over H in chunks of BLOCK_H
    acc = tl.full((B_CONST, BLOCK_W), float('-inf'), dtype=tl.float32)
    for h0 in tl.range(0, H, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        ptr = offs_b[:, None] * C * H * W + c * H * W + offs_h[None, :] * W + offs_w[None, :]
        mask = (offs_h[:, None] < H) & mask_w[None, :]
        tile = tl.load(X + ptr, mask=mask, other=float('-inf'))
        acc = tl.maximum(acc, tl.max(tile, axis=1))
    res = tl.sum(acc, axis=0)  # [BLOCK_W]
    tl.store(Out + offs_w * C + c, res, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((W, C), device=x.device, dtype=torch.float32)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (W // BLOCK_W, C)
        _max_einsum_kernel[grid](
            x, out, B, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, B_CONST=B, C_CONST=C,
        )
        return out
