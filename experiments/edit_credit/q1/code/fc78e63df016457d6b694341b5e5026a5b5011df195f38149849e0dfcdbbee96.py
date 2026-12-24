import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, M, N, SM, SN,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    src_m = (offs_m - SM) % M
    src_n = (offs_n - SN) % N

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
        sm = int(self.shift[0])
        sn = int(self.shift[1])

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _roll_kernel[grid](x, y, M, N, sm, sn, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
