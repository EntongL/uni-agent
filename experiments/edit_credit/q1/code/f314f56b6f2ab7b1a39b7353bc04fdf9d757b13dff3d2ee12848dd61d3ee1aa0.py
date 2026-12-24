import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_kernel(X, N, condition, BLOCK_SIZE: tl.constexpr):
    # in-place: X = where(X > condition, X, condition)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    cond = tl.full((), condition, dtype=x.dtype)
    res = tl.where(x > cond, x, cond)
    tl.store(X + offs, res, mask=mask)


@triton.jit
def _roll_kernel(X, OUT, N, N0, N1, N2, s0, s1, BLOCK_SIZE: tl.constexpr):
    # OUT[(i+s0)%N0, (j+s1)%N1, k] = X[i, j, k]
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    k = offs % N2
    r = offs // N2
    j = r % N1
    i = r // N1
    si = (i + s0) % N0
    sj = (j + s1) % N1
    out_off = ((si * N1) + sj) * N2 + k
    x = tl.load(X + offs, mask=mask)
    tl.store(OUT + out_off, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        cond = self.condition_tensor
        if torch.is_tensor(cond):
            cond_val = float(cond.item())
        else:
            cond_val = float(cond)

        x = x.contiguous()
        N0 = x.shape[0]
        N1 = x.shape[1]
        N2 = x.shape[2]
        numel = x.numel()

        BLOCK = 1024
        grid_w = (numel + BLOCK - 1) // BLOCK
        _where_kernel[(grid_w,)](x, numel, cond_val, BLOCK_SIZE=BLOCK)

        s0 = int(self.shift[0]) % N0
        s1 = int(self.shift[1]) % N1
        out = torch.empty_like(x)
        grid_r = (numel + BLOCK - 1) // BLOCK
        _roll_kernel[(grid_r,)](x, out, numel, N0, N1, N2, s0, s1, BLOCK_SIZE=BLOCK)
        return out
