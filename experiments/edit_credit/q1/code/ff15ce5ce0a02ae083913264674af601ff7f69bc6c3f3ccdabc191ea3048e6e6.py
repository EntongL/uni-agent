import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_pow_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp / denom)
    tl.store(Out + row * N + cols, log_softmax * log_softmax, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(cols)
        _logsoftmax_pow_kernel[(rows,)](x, out, cols, BLOCK_N=BLOCK_N)
        return out
