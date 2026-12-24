import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, B, C, H, W,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                        B_CONST: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    offs_k = tl.arange(0, B_CONST)
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)
    ptr = ((offs_k[:, None, None] * C + i) * H
           + offs_h[None, :, None]) * W + offs_w[None, None, :]
    tile = tl.load(X + ptr, mask=mask[None, :, :], other=float('-inf'))
    tl.store(Out + i * W + j, tl.max(tile))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((C, W), device=x.device, dtype=torch.float32)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (H // BLOCK_H, W // BLOCK_W)
        _max_einsum_kernel[grid](
            x, out, B, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, B_CONST=B,
        )
        return out
