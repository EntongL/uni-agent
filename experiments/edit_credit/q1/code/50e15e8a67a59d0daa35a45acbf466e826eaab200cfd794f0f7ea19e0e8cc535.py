import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_exp_kernel(X, OUT,
                    M, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # x1 = X[:, :N], x2 = X[:, N:2N]
    x1 = tl.load(X + offs_m[:, None] * (2 * N) + offs_n[None, :], mask=mask)
    x2 = tl.load(X + offs_m[:, None] * (2 * N) + (N + offs_n)[None, :], mask=mask)

    y = x1 * tl.sigmoid(x2)
    y = tl.exp(y)

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last = shape[-1]
        N = last // 2
        M = x.numel() // last
        out = torch.empty((M * N,), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _glu_exp_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
