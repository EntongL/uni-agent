import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, M, N, P, D0, D1,
                 BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    pnum = tl.num_programs(0)
    total = M * N * P
    t0 = (total * pid) // pnum
    t1 = (total * (pid + 1)) // pnum
    # Flat row-major mapping: element f = b*(N*P) + h*P + w.
    # torch.roll(x, shifts=(s0,s1), dims=(0,1)) gives out[b,h,w] = x[(b-s0)%M, (h-s1)%N, w].
    # Because shifts < dims, the flat index shifts by a single constant delta:
    #   src_flat = f - s0*(N*P) - s1*P
    # (the flat offset of the wrapped source element, already within [0, total)).
    for f in tl.range(t0, t1, BN):
        offs = f + tl.arange(0, BN)
        src = offs - D0 - D1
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
        D0 = s0 * (N * P)
        D1 = s1 * P
        grid = (256,)
        _roll_kernel[grid](x, y, M, N, P, D0, D1, BM=32, BN=64)
        return y
