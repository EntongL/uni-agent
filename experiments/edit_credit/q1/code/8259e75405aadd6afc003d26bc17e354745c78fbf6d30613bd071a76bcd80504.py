import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_pow2_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp / sum_exp)
    tl.store(Out + row * N + offs, log_softmax * log_softmax, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows = x.shape[0]
        n = x.shape[1]
        BLOCK = triton.next_power_of_2(n)
        _logsoftmax_pow2_kernel[(rows,)](x, out, n, BLOCK=BLOCK)
        return out
