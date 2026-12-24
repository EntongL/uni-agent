import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_2d_kernel(X_PTR, OUT_PTR, M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X_PTR + offs_m[:, None] * N + offs_n[None, :], mask=mask2d)
    # softplus(x) = ln(1 + exp(x))
    result = tl.log(1.0 + tl.exp(x))
    tl.store(OUT_PTR + offs_m[:, None] * N + offs_n[None, :], result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_detached = torch.detach(x)
        M, N = x_detached.shape
        out = torch.empty_like(x_detached)
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _softplus_2d_kernel[grid](x_detached, out, M, N,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
