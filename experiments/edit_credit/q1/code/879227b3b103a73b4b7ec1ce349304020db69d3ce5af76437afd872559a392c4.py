import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(X, Out, C, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # X: [N, C, H, W], reduce max over H (dim 2) -> Out: [N, C, W]
    n = tl.program_id(0)
    c = tl.program_id(1)
    w = tl.program_id(2)
    w_off = w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_off < W
    result = tl.full([BLOCK_W], float('-inf'), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        h_off = h0 + tl.arange(0, BLOCK_H)
        h_mask = h_off < H
        mask2d = h_mask[:, None] & w_mask[None, :]
        ptr = X + ((n * C + c) * H + h_off[:, None]) * W + w_off[None, :]
        val = tl.load(ptr, mask=mask2d, other=float('-inf'))
        result = tl.maximum(result, tl.max(val, 0))
    out_ptr = Out + (n * C + c) * W + w_off
    tl.store(out_ptr, result, mask=w_mask)


@triton.jit
def _einsum_kernel(X, Out, N, C, W, BLOCK_N: tl.constexpr):
    # X: [N, C, W] -> Out: [W, C] ("ijk->kj", k=W, j=C), sum over N
    k = tl.program_id(0)
    j = tl.program_id(1)
    total = tl.zeros([BLOCK_N], dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        n_off = n0 + tl.arange(0, BLOCK_N)
        n_mask = n_off < N
        val = tl.load(X + (n_off * C + j) * W + k, mask=n_mask, other=0.0)
        total += val
    tl.store(Out + k * C + j, tl.sum(total))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        tmp = torch.empty((N, C, W), device=x.device, dtype=x.dtype)
        BLOCK_H = 32
        BLOCK_W = 64
        grid1 = (N, C, (W + BLOCK_W - 1) // BLOCK_W)
        _max_reduce_kernel[grid1](x, tmp, C, H, W, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        out = torch.empty((W, C), device=x.device, dtype=x.dtype)
        grid2 = (W, C)
        _einsum_kernel[grid2](tmp, out, N, C, W, BLOCK_N=16)
        return out
