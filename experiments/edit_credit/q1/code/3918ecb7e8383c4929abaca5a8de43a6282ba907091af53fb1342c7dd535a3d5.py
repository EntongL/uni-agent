import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, M, N, sh_m, sh_n,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    src_m = (offs_m - sh_m) % M
    src_n = (offs_n - sh_n) % N

    src = X + src_m[:, None] * N + src_n[None, :]
    dst = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(dst, tl.load(src))


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        y = torch.empty_like(x)
        M, N = x.shape[0], x.shape[1]
        sh_m = self.shift[0] % M
        sh_n = self.shift[1] % N

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _roll_kernel[grid](x, y, M, N, sh_m, sh_n, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
