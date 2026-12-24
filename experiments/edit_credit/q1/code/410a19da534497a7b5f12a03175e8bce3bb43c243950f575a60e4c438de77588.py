import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# LogSoftmax(dim=1) computed in Triton (numerically stable via max-subtraction).
@triton.jit
def _logsoftmax_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    # log_softmax along dim=1: (x - x_max) - log(sum(exp(x - x_max)))
    logsm = (x - x_max) - tl.log(denom)

    tl.store(Y + row * N + offs, logsm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()
        logsm = torch.empty_like(x)
        if ndim == 1:
            n = x.shape[0]
            xc = x.view(1, n)
            yc = logsm.view(1, n)
            BLOCK_SIZE = triton.next_power_of_2(n)
            _logsoftmax_kernel[(1,)](xc, yc, n, BLOCK_SIZE=BLOCK_SIZE)
            return F.gelu(logsm.view(n))
        # general: reduce over last dim
        last = x.shape[-1]
        rows = x.numel() // last
        xc = x.view(rows, last)
        yc = logsm.view(rows, last)
        BLOCK_SIZE = triton.next_power_of_2(last)
        _logsoftmax_kernel[(rows,)](xc, yc, last, BLOCK_SIZE=BLOCK_SIZE)
        return F.gelu(logsm.view(shape))
