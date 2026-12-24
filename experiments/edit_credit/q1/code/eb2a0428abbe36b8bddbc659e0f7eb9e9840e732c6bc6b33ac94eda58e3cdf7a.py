import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(x1, x2, out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base1 = x1 + row * N
    base2 = x2 + row * N

    acc = tl.full((), 1.0, dtype=x1.dtype.element_ty)
    neg = 0.0
    zerocnt = 0.0

    for i in range(0, N, BLOCK_N):
        offs = i + tl.arange(0, BLOCK_N)
        mask = offs < N
        a = tl.load(base1 + offs, mask=mask, other=1.0)
        b = tl.load(base2 + offs, mask=mask, other=1.0)
        diff = a - b
        t = tl.where(mask, diff, 1.0)

        iszero = tl.where(t == 0.0, 1.0, 0.0)
        zerocnt += tl.sum(iszero, axis=0)
        neg += tl.sum(tl.where(t < 0.0, 1.0, 0.0), axis=0)

        absval = tl.where(t == 0.0, 1.0, tl.abs(t))
        logsum = tl.sum(tl.log(absval), axis=0)
        acc = acc * tl.exp(logsum)

    sign = tl.where((neg % 2.0) > 0.0, -1.0, 1.0)
    res = sign * acc
    res = tl.where(zerocnt > 0.0, 0.0, res)
    tl.store(out + row, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_N = min(triton.next_power_of_2(N), 1024)
        _prod_kernel[(M,)](x1, x2, out, M, N, BLOCK_N=BLOCK_N)
        return out
