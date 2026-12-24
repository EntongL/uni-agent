import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, B, C, H, W, DIM,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    acc = tl.full([1], float('-inf'), dtype=tl.float32)
    for k in tl.range(0, B):
        base = (k * C + i) * H + j * W
        offs_h = tl.arange(0, BLOCK_H)
        offs_w = tl.arange(0, BLOCK_W)
        mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)
        ptr = base + offs_h[:, None] * W + offs_w[None, :]
        if DIM == 2:
            tile = tl.load(X + ptr, mask=mask, other=float('-inf'))
            m = tl.max(tile, axis=0)
            acc = tl.maximum(acc, tl.max(m))
        else:
            tile = tl.load(X + ptr, mask=mask, other=float('-inf'))
            m = tl.max(tile, axis=1)
            acc = tl.maximum(acc, tl.max(m))
    tl.store(Out + i * W + j, acc)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((C, W), device=x.device, dtype=torch.float32)
        BLOCK_H = 128
        BLOCK_W = 128
        grid = (H // BLOCK_H, W // BLOCK_W)
        _max_einsum_kernel[grid](
            x, out, B, C, H, W, self.dim,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
