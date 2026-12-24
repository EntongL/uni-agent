import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y, M, N, K, s0, s1, TOTAL, T, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    i0 = s0 % M
    j0 = s1 % N
    for t in range(pid, T, npg):
        base = t * BLOCK
        offs = tl.arange(0, BLOCK)
        m = base + offs
        r = m // K
        c = m % K
        i = r // N
        j = r % N
        si = (i - s0) % M
        sj = (j - s1) % N
        src = (si * N + sj) * K + c
        tl.store(Y + m, tl.load(X + src))
    _ = i0
    _ = j0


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
        total = M * N * K
        BLOCK = 1024
        T = (total + BLOCK - 1) // BLOCK
        _roll3d_kernel[(256,)](
            x, y, M, N, K, s0, s1, total, T, BLOCK=BLOCK
        )
        return y
