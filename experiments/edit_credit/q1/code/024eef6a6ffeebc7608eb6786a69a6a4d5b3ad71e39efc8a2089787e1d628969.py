import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    xmax = tl.max(x, axis=0)
    shifted = x - xmax
    exp = tl.exp(shifted)
    sumexp = tl.sum(exp, axis=0)
    logsoft = shifted - tl.log(sumexp)
    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1)
    e = tl.exp(2.0 * logsoft)
    out = (e - 1.0) / (e + 1.0)
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        x2 = x.reshape(-1, self.input_size)
        M, N = x2.shape
        out = torch.empty_like(x2)
        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_tanh_kernel[(M,)](x2, out, M, N, BLOCK_N=BLOCK_N)
        return out.reshape(shape)
