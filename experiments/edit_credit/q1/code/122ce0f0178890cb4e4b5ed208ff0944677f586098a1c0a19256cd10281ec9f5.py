import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_pow_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    shifted = x - x_max
    exp = tl.exp(shifted)
    log_sum_exp = tl.log(tl.sum(exp, axis=0))
    log_softmax = shifted - log_sum_exp
    result = log_softmax * log_softmax
    tl.store(Out + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows = x.shape[0]
        n = x.shape[1]
        BLOCK = triton.next_power_of_2(n)
        _logsoftmax_pow_kernel[(rows,)](x, out, n, BLOCK=BLOCK)
        return out
