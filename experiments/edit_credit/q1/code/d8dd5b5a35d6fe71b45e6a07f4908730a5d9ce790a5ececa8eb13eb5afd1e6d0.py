import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(X, OUT, N, N0, N1, N2, s0, s1, condition, BLOCK_SIZE: tl.constexpr):
    # Fused: OUT[(i+s0)%N0, (j+s1)%N1, k] = where(X[i,j,k] > condition, X[i,j,k], condition)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # decompose output linear index o -> (si, sj, k)
    k = offs % N2
    r = offs // N2
    sj = r % N1
    si = r // N1

    # recover source index (i, j) such that (si, sj) = (i+s0)%N0, (j+s1)%N1
    i = (si - s0) % N0
    j = (sj - s1) % N1
    src = ((i * N1) + j) * N2 + k

    x = tl.load(X + src, mask=mask)
    cond = tl.full((), condition, dtype=x.dtype)
    res = tl.where(x > cond, x, cond)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        N0 = x.shape[0]
        N1 = x.shape[1]
        N2 = x.shape[2]
        numel = x.numel()

        cond = self.condition_tensor
        cond_val = float(cond)

        s0 = int(self.shift[0]) % N0
        s1 = int(self.shift[1]) % N1
        out = torch.empty_like(x)

        BLOCK = 1024
        grid = (numel + BLOCK - 1) // BLOCK
        _where_roll_kernel[(grid,)](x, out, numel, N0, N1, N2, s0, s1, cond_val, BLOCK_SIZE=BLOCK)
        return out
