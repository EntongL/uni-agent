import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, N, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # X shape: [N, C, H, W]; C fixed small (3). dim=2 (H) max.
    # out[k, j] = sum_i max_h X[i, k, h, j]  -> shape [W, W]
    # program handles one output column j (and a tile of rows k)
    pid = tl.program_id(0)
    j = pid
    k_start = tl.program_id(1) * BLOCK_K
    for i in range(N):
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            # load tile [BLOCK_H, BLOCK_K] at (i, k, h, j)
            k = k_start + tl.arange(0, BLOCK_K)
            hmask = h < H
            kmask = k < W
            ptr = X + ((i * C + 0) * H + h[:, None]) * W + j  # placeholder
            # build proper pointer: X[i, k, h, j] with C stride
            idx = ((i * C + k[None, :]) * H + h[:, None]) * W + j
            tile = tl.load(X + idx, mask=hmask[:, None] & kmask[None, :], other=float('-inf'))
            colmax = tl.max(tile, axis=0)  # [BLOCK_K]
            acc = tl.load(Out + k, mask=kmask, other=0.0)
            tl.store(Out + k, acc + colmax, mask=kmask)


@triton.jit
def _max_einsum(X, Out, N, H, W, BLOCK: tl.constexpr):
    # Each program: one output row k (== input channel k), accumulate over i and j
    # out[k, j] = sum_i max_h X[i, k, h, j]
    k = tl.program_id(0)
    for j0 in range(0, W, BLOCK):
        j = j0 + tl.arange(0, BLOCK)
        jmask = j < W
        acc = tl.zeros([BLOCK], dtype=X.dtype.element_ty)
        for i in range(N):
            # max over h of X[i, k, h, j]
            colmax = tl.full([BLOCK], float('-inf'), dtype=X.dtype.element_ty)
            for h0 in range(0, H, BLOCK):
                h = h0 + tl.arange(0, BLOCK)
                hmask = h < H
                ptr = X + ((i * 3 + k) * H + h) * W + j
                vals = tl.load(ptr, mask=hmask & jmask, other=float('-inf'))
                colmax = tl.maximum(colmax, vals)
            acc += colmax
        tl.store(Out + k * W + j, acc, mask=jmask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((W, W), dtype=x.dtype, device=x.device)
        BLOCK = 64
        grid = (C, )
        _max_einsum[grid](x, out, N, H, W, BLOCK=BLOCK)
        return out
