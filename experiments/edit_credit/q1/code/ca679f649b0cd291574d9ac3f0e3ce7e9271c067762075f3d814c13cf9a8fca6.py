import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, Out, N, C, H, W, BLOCK_H: tl.constexpr):
    # X: [N, C, H, W]; out[k, j] = sum_n max_h X[n, j, h, k]  (k in W, j in C)
    k = tl.program_id(0)
    j = tl.program_id(1)
    total = tl.zeros([N], dtype=tl.float32)
    for n in range(0, N):
        m = tl.full([BLOCK_H], float('-inf'), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h_off = h0 + tl.arange(0, BLOCK_H)
            h_mask = h_off < H
            val = tl.load(X + ((n * C + j) * H + h_off) * W + k, mask=h_mask, other=float('-inf'))
            m = tl.maximum(m, val)
        total = tl.where(tl.arange(0, N) == n, tl.max(m), total)
    tl.store(Out + k * C + j, tl.sum(total))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((W, C), device=x.device, dtype=x.dtype)
        BLOCK_H = 128
        grid = (W, C)
        _fused_kernel[grid](x, out, N, C, H, W, BLOCK_H=BLOCK_H)
        return out
