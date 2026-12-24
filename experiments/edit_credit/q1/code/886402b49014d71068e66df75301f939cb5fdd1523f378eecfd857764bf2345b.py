import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    x_max = tl.where(tl.isinf(x_max), 0.0, x_max)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    # log_softmax along dim=1
    logsm = tl.log(exp_x) - tl.log(denom)

    # GELU, approximate='none': 0.5 * x * (1 + erf(x / sqrt(2)))
    SQRT2 = tl.sqrt(2.0)
    gelu = 0.5 * logsm * (1.0 + tl.erf(logsm / SQRT2))

    tl.store(Y + row * N + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()
        out = torch.empty_like(x)
        if ndim == 1:
            n = x.shape[0]
            y = out.view(1, n)
            BLOCK_SIZE = triton.next_power_of_2(n)
            _logsoftmax_gelu_kernel[(1,)](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
            return y.view(n)
        # general: reduce over last dim
        last = x.shape[-1]
        rows = x.numel() // last
        xc = x.view(rows, last)
        yc = out.view(rows, last)
        BLOCK_SIZE = triton.next_power_of_2(last)
        _logsoftmax_gelu_kernel[(rows,)](xc, yc, last, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(shape)
