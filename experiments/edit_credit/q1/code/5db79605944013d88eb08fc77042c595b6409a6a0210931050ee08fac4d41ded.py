import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_base + offs, mask=mask, other=float('-inf'))
    xmax = tl.max(x, 0)
    # shift for numerical stability
    xshift = x - xmax
    ex = tl.exp(xshift)
    denom = tl.sum(ex, 0)
    log_denom = tl.log(denom)
    # log_softmax = x - xmax - log(sum(exp(x - xmax)))
    ls = x - xmax - log_denom
    ls = ls - 0.5
    tl.store(OUT + row * N + offs, ls, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _log_softmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
