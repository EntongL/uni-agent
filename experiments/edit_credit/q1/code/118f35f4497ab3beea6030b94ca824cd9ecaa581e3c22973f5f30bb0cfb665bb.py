import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(X, Out, N, H, W, BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # X: [N, C, H, W], reduce max over C (dim 1) -> Out: [N, H, W]
    n = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)
    h_off = h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_off = w * BLOCK_W + tl.arange(0, BLOCK_W)
    h_mask = h_off < H
    w_mask = w_off < W
    mask2d = h_mask[:, None] & w_mask[None, :]
    result = tl.full([BLOCK_H, BLOCK_W], float('-inf'), dtype=tl.float32)
    for c in range(0, N):
        ptr = X + (n * N + c) * H * W + h_off[:, None] * W + w_off[None, :]
        val = tl.load(ptr, mask=mask2d, other=float('-inf'))
        result = tl.maximum(result, val)
    out_ptr = Out + n * H * W + h_off[:, None] * W + w_off[None, :]
    tl.store(out_ptr, result, mask=mask2d)


@triton.jit
def _einsum_kernel(X, Out, N, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # X: [N, H, W] -> Out: [W, H] (kj) where k=W index, j=H index
    k = tl.program_id(0)
    j = tl.program_id(1)
    total = 0.0
    for n in range(0, N):
        total += tl.load(X + (n * H + j) * W + k)
    tl.store(Out + k * H + j, total)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        tmp = torch.empty((N, H, W), device=x.device, dtype=x.dtype)
        BLOCK_H = 32
        BLOCK_W = 32
        grid1 = (N, tl.cdiv(H, BLOCK_H), tl.cdiv(W, BLOCK_W))
        _max_reduce_kernel[grid1](x, tmp, C, H, W, BLOCK_N=1, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        out = torch.empty((W, H), device=x.device, dtype=x.dtype)
        grid2 = (W, H)
        _einsum_kernel[grid2](tmp, out, N, H, W, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
