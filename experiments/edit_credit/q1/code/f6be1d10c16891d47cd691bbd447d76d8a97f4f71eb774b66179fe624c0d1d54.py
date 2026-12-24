import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(X, OUT,
                        M, N, K,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    m2d = mask_m[:, None]
    n2d = mask_n[None, :]

    NEG = float("-inf")

    c0 = tl.load(X + offs_m[:, None] * (N * K) + offs_n[None, :] * K,
                 mask=m2d & n2d, other=NEG)
    s0 = tl.sigmoid(c0)
    v0 = c0 * s0
    c1 = tl.load(X + (offs_m[:, None] + 1) * (N * K) + offs_n[None, :] * K,
                 mask=m2d & n2d, other=NEG)
    s1 = tl.sigmoid(c1)
    v1 = c1 * s1
    c2 = tl.load(X + (offs_m[:, None] + 2) * (N * K) + offs_n[None, :] * K,
                 mask=m2d & n2d, other=NEG)
    s2 = tl.sigmoid(c2)
    v2 = c2 * s2

    best_val = v0
    best_idx = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
    g1 = (v1 > best_val) | ((v1 == best_val) & (best_idx != 0))
    best_val = tl.where(g1, v1, best_val)
    best_idx = tl.where(g1, 1, best_idx)
    g2 = (v2 > best_val) | ((v2 == best_val) & (best_idx != 1))
    best_val = tl.where(g2, v2, best_val)
    best_idx = tl.where(g2, 2, best_idx)

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :],
             best_idx.to(tl.int64), mask=m2d & n2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape[0], x.shape[1], x.shape[2] * x.shape[3]
        out = torch.empty((M, N, K), device=x.device, dtype=torch.int64)

        BLOCK_M = 16
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_argmax_kernel[grid](x, out, M, N, K,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=1)
        return out
