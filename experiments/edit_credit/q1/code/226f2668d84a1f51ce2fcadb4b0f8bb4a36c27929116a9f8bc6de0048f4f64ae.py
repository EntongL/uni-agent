import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, Out, M, N, DIAG, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :])
    mask = offs_m[:, None] + DIAG <= offs_n[None, :]
    x = tl.where(mask, x, 0.0)
    r = tl.math.fmod(x, 3.0)
    r = tl.where((r < 0.0), r + 3.0, r)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], r)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_remainder_kernel[grid](x, out, M, N, self.diagonal,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
