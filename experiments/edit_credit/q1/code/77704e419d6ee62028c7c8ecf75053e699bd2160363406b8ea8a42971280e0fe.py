import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Out,
                            M, N,
                            BLOCK_SIZE: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # column of x (row-major: element (row, col) is at row*N + col)
    x = tl.load(X + offs * N + col, mask=mask, other=0.0)

    # LogSoftmax along dim=0 (reduction over the M rows)
    m = tl.max(x, 0)
    xs = x - m
    expx = tl.where(mask, tl.exp(xs), 0.0)
    s = tl.sum(expx, 0)
    logp = xs - tl.log(s)

    # GELU, erf approximation (matches F.gelu default)
    sqrt2 = 1.4142135623730951
    y = 0.5 * logp * (1.0 + tl.erf(sqrt2 * logp))

    tl.store(Out + offs * N + col, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(M)
        _logsoftmax_gelu_kernel[(N,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
