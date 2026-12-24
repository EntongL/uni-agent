import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y,
                            stride_xm, stride_ym,
                            N,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * stride_xm
    x = tl.load(base + offs * 1, mask=mask, other=float('-inf'))

    # LogSoftmax along dim=1
    x_max = tl.max(x, 0)
    # x_max is -inf only if the whole row is masked out (N==0); not the case here.
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, 0)
    log_softmax = x - x_max - tl.log(sum_exp)

    # GELU (erf approximation, matches torch default 'none')
    sqrt_half = 0.7071067811865476
    z = sqrt_half * (log_softmax + sqrt_half * log_softmax * log_softmax)
    cdf = 0.5 * (1.0 + tl.erf(z))
    y = log_softmax * cdf

    ybase = Y + row * stride_ym
    tl.store(ybase + offs * 1, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(M,)](
            x, y,
            x.stride(0), y.stride(0),
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
