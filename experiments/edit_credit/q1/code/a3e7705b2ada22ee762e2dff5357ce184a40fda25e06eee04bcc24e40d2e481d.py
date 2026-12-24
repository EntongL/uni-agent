import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_kernel(X, Y,
                       stride_xm, stride_ym,
                       N,
                       BLOCK_SIZE: tl.constexpr):
    # One program per row; LogSoftmax(dim=1) fused in-kernel.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base_x = X + row * stride_xm
    base_y = Y + row * stride_ym
    x = tl.load(base_x + offs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, 0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, 0)
    log_softmax = x - x_max - tl.log(sum_exp)

    tl.store(base_y + offs, log_softmax, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.gelu = nn.GELU()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        ls = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_kernel[(M,)](
            x, ls,
            x.stride(0), ls.stride(0),
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        x = self.gelu(ls)
        return [x]
