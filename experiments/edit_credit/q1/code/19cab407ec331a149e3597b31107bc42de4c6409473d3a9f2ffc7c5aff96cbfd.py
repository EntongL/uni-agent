import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_softmax_kernel(X, OUT,
                        M, N,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    xneg = -x
    xneg = tl.where(mask, xneg, float("-inf"))
    m = tl.max(xneg, 0)
    e = tl.exp(xneg - m)
    s = tl.sum(e, 0)
    out = e / s
    obase = OUT + row * N
    tl.store(obase + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _neg_softmax_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
