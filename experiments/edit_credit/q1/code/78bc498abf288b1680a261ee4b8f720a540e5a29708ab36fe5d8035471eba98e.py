import torch
import triton
import triton.language as tl


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def _pdt_kernel(xp, op, R, C, S0, S1, S2, BLK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    base = i * S0 + j * S1
    ks = tl.arange(0, BLK)
    v = tl.load(xp + base + ks, mask=ks < S2, other=1.0)
    acc = tl.reduce(v, 0, _mul)
    if i >= j:
        tl.store(op + i * C + j, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        d = self.dim
        s0, s1, s2 = x.shape
        if d == 0:
            K = s0
            M, N = s1, s2
            S0, S1 = s1 * s2, s2
        elif d == 1:
            K = s1
            M, N = s0, s2
            S0, S1 = s0 * s2, s2
        else:
            K = s2
            M, N = s0, s1
            S0, S1 = s0 * s1, s1
        out = torch.zeros((M, N), device=x.device, dtype=x.dtype)
        blk = triton.next_power_of_2(K)
        _pdt_kernel[(M, N)](x, out, M, N, S0, S1, K, BLK=blk)
        return out
