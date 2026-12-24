import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    lse = x_max + tl.log(tl.sum(e, axis=0))
    logsm = x - lse
    # tanh(z) = (exp(2z) - 1) / (exp(2z) + 1)
    t = tl.exp(2.0 * logsm)
    out = (t - 1.0) / (t + 1.0)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.input_size
        rows = x.numel() // N
        BLOCK = triton.next_power_of_2(N)
        _logsoftmax_tanh_kernel[(rows,)](x, out, N, BLOCK=BLOCK)
        return out
