import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y, M, N, K, s0, s1, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * BLOCK_R
    offs_r = r0 + tl.arange(0, BLOCK_R)
    i = offs_r // N
    j = offs_r % N
    si = (i - s0) % M
    sj = (j - s1) % N
    offs_k = tl.arange(0, BLOCK_K)
    dst = offs_r[:, None] * K + offs_k[None, :]
    src = (si * N + sj)[:, None] * K + offs_k[None, :]
    x = tl.load(X + src)
    tl.store(Y + dst, x)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        M, N, K = x.shape
        y = torch.empty_like(x)
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        BLOCK_K = max(1, triton.next_power_of_2(K))
        BLOCK_R = 8
        R = M * N
        grid = (R // BLOCK_R,)
        _roll3d_kernel[grid](
            x, y, M, N, K, s0, s1, BLOCK_R=BLOCK_R, BLOCK_K=BLOCK_K
        )
        return y
