import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_flatten_kernel(Xp, Op, M, W,
                                 BLOCK_M: tl.constexpr, BLOCK_W: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // W
    w = pid % W

    offs_w = tl.arange(0, BLOCK_W)
    base = Xp + m * (N * N * W)

    rank = tl.zeros((N, BLOCK_W), tl.int32)
    for kk in tl.static_range(N):
        xvkk = tl.load(base + kk * W + offs_w)  # (BLOCK_W,)
        for jj in tl.static_range(N):
            xvjj = tl.load(base + jj * W + offs_w)  # (BLOCK_W,)
            less = (xvjj < xvkk) & (kk > jj)
            eq_before = (xvjj == xvkk) & (kk > jj)
            rank = rank + (less.to(tl.int32) + eq_before.to(tl.int32))

    offs_k = tl.arange(0, N)
    tl.store(Op + m * (N * W) + offs_k[:, None] * W + offs_w[None, :], rank)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, K, H, Wd = x.shape
        M = B * H
        W = Wd
        out = torch.empty((B * K * H * Wd), device=x.device, dtype=torch.int64)
        grid = (M * W,)
        _argsort_dim1_flatten_kernel[(grid,)](x, out, M, W,
                                              BLOCK_M=B, BLOCK_W=W, N=K)
        return out
