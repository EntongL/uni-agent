import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsq_mul_kernel(X, Y, Out,
                     M, N, scaling_factor,
                     TILE_M: tl.constexpr, TILE_N: tl.constexpr, K_BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = pid_k * K_BLOCK + tl.arange(0, K_BLOCK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None]
    mask3d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * K_BLOCK + offs_k[None, :], mask=mask2d, other=0.0)
    y = tl.load(Y + offs_n[:, None] * K_BLOCK + offs_k[None, :], mask=mask_n[:, None], other=0.0)

    prod = x[:, None, :] * y[None, :, :]
    prod = prod * scaling_factor

    optr = Out + offs_m[:, None, None] * (N * K_BLOCK) + offs_n[None, :, None] * K_BLOCK + offs_k[None, None, :]
    tl.store(optr, prod, mask=mask3d)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        x = x.contiguous()
        y = y.contiguous()
        M, K = x.shape
        N = y.shape[0]

        out = torch.empty((M, N, K), dtype=x.dtype, device=x.device)

        TILE_M = 16
        TILE_N = 16
        K_BLOCK = _next_pow2(K)

        grid = (triton.cdiv(M, TILE_M), triton.cdiv(N, TILE_N), triton.cdiv(K, K_BLOCK))
        _unsq_mul_kernel[grid](x, y, out, M, N, scaling_factor,
                               TILE_M=TILE_M, TILE_N=TILE_N, K_BLOCK=K_BLOCK)
        return out
