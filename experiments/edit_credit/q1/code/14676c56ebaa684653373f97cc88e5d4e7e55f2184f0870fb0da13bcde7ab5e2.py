import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batch_max_kernel(X, Temp, C, H, W,
                       BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    k = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    base = (k * C + i) * H + j * W
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)
    ptr = base + offs_h[:, None] * W + offs_w[None, :]
    tile = tl.load(X + ptr, mask=mask, other=float('-inf'))
    m = tl.max(tile, axis=1)
    tl.store(Temp + k * (C * W) + i * W + j, m)


@triton.jit
def _combine_kernel(Temp, Out, B, C, W, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    if idx >= C * W:
        return
    i = idx // W
    j = idx % W
    acc = float('-inf')
    for k in range(0, B):
        v = tl.load(Temp + k * (C * W) + i * W + j)
        acc = tl.maximum(acc, v)
    tl.store(Out + idx, acc)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        dev = x.device
        temp = torch.empty((B, C, W), device=dev, dtype=torch.float32)
        out = torch.empty((C, W), device=dev, dtype=torch.float32)
        _batch_max_kernel[(B, H, W)](x, temp, C, H, W,
                                     BLOCK_H=1, BLOCK_W=W, num_warps=4)
        _combine_kernel[(C * W,)](temp, out, B, C, W, BLOCK=1, num_warps=1)
        return out
