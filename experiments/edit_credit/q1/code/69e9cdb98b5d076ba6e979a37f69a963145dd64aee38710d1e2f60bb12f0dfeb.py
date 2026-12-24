import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, B, C, H, W,
                       BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                       B_CONST: tl.constexpr, C_CONST: tl.constexpr):
    i = tl.program_id(0)  # h tile index
    j = tl.program_id(1)  # w tile index
    offs_b = tl.arange(0, B_CONST)
    offs_c = tl.arange(0, C_CONST)
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    h = i * BLOCK_H + offs_h
    w = j * BLOCK_W + offs_w
    mask = (h[:, None] < H) & (w[None, :] < W)
    # load [B, C, BLOCK_H, BLOCK_W]
    ptr = (offs_b[:, None, None, None] * C + offs_c[None, :, None, None]) * H * W \
        + h[None, None, :, None] * W + w[None, None, None, :]
    tile = tl.load(X + ptr, mask=mask[None, None, :, :], other=float('-inf'))
    # max over batch (axis 0) -> [C, BLOCK_H, BLOCK_W], then sum over channels (axis 0)
    res = tl.sum(tl.max(tile, axis=0), axis=0)  # [BLOCK_H, BLOCK_W]
    # store transposed: out[w, h] = res[h, w]; out shape [W, H]
    tl.store(Out + w[None, :] * H + h[:, None], res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((W, H), device=x.device, dtype=torch.float32)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (H // BLOCK_H, W // BLOCK_W)
        _max_einsum_kernel[grid](
            x, out, B, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, B_CONST=B, C_CONST=C,
        )
        return out
