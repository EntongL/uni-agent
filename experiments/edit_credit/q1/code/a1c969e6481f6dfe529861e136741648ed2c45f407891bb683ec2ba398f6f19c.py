import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT,
                 M, N,
                 BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x1 = tl.load(X1 + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X2 + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    d = x1 - x2

    sign = tl.sum(tl.where(d < 0, 1, 0), axis=0) % 2
    s = tl.log(tl.abs(d) + 1e-30)
    s = tl.where(mask, s, float("-inf"))
    m = tl.max(s, axis=0)
    t = tl.exp(s - m)
    t = tl.where(mask, t, 0.0)
    logp = m + tl.log(tl.sum(t, axis=0))

    p = tl.exp(logp)
    if sign == 1:
        p = -p
    tl.store(OUT + row, p.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty(M, dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
