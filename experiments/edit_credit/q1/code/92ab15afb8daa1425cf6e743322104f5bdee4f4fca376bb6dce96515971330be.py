import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y, M, N, K, s0, s1, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row = pid_m * N + pid_n
    i = row // N
    j = row % N
    si = (i - s0) % M
    sj = (j - s1) % N
    src_base = (si * N + sj) * K
    dst_base = row * K
    offs_k = tl.arange(0, BLOCK_K)
    for base in tl.range(0, K, BLOCK_K):
        offs = base + offs_k
        x = tl.load(X + src_base + offs)
        tl.store(Y + dst_base + offs, x)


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
        grid = (M, N)
        _roll3d_kernel[grid](
            x, y, M, N, K, s0, s1, BLOCK_K=BLOCK_K
        )
        return y
