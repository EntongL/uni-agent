import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, M, N, P, S0, S1,
                 BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    pnum = tl.num_programs(0)
    total = M * N * P
    t0 = (total * pid) // pnum
    t1 = (total * (pid + 1)) // pnum
    HP = N * P
    for f in tl.range(t0, t1, BN):
        offs = f + tl.arange(0, BN)
        # dst element (b, h, w) at flat index f = b*HP + h*P + w.
        # torch.roll(x, shifts=(S0,S1), dims=(0,1)): out[b,h,w] = x[(b-S0)%M, (h-S1)%N, w].
        b = offs // HP
        r = offs % HP
        h = r // P
        w = r % P
        sb = (b - S0) % M
        sh = (h - S1) % N
        src = sb * HP + sh * P + w
        tl.store(Y + offs, tl.load(X + src))


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        y = torch.empty_like(x)
        M, N, P = x.shape
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        grid = (256,)
        _roll_kernel[grid](x, y, M, N, P, s0, s1, BM=32, BN=64)
        return y
