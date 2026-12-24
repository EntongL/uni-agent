import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_pow_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    logsumexp = x_max + tl.log(tl.sum(exp, axis=0))
    log_softmax = x - logsumexp
    tl.store(Out + row * N + cols, log_softmax * log_softmax, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = triton.next_power_of_2(N)
        _logsoftmax_pow_kernel[(M,)](x, out, N, BLOCK=BLOCK)
        return out
