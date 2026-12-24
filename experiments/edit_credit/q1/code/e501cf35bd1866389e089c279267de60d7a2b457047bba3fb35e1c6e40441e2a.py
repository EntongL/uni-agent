import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Out,
                            M, N,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))

    # LogSoftmax along dim=1
    m = tl.max(x, 0)
    x = x - m
    expx = tl.exp(x)
    s = tl.sum(expx, 0)
    logp = x - tl.log(s)

    # GELU (erf approximation, matches F.gelu default)
    sqrt2 = 1.4142135623730951
    arg = sqrt2 * logp
    t = tl.sqrt(arg * arg)
    sign = tl.where(arg < 0, -1.0, 1.0)
    erf_approx = sign * (1.0 - tl.exp(-t * t * (0.3527242134622268
                                                + t * (0.7003830344433149
                                                + t * (0.2901486770294192
                                                + t * 0.0557486609482163))))
    y = 0.5 * logp * (1.0 + erf_approx)

    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
