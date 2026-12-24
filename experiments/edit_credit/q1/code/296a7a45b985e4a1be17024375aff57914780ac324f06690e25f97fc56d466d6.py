import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_cat_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp / sum_exp)
    # first half: log_softmax
    tl.store(Out + row * (2 * N) + offs, log_softmax, mask=mask)
    # second half: zeros
    tl.store(Out + row * (2 * N) + N + offs, tl.zeros([BLOCK_N], dtype=tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super(ModelNew, self).__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 2 * x.shape[1]), dtype=x.dtype, device=x.device)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_cat_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
