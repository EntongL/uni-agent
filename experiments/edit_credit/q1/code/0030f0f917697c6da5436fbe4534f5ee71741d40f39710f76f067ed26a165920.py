import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf')).to(tl.float32)
    xmax = tl.max(x, axis=0)
    # log-sum-exp for numerically stable log-softmax
    lse = xmax + tl.log(tl.sum(tl.exp(x - xmax), axis=0))
    logsoft = x - lse
    # tanh via the form stable for y <= 0 (log-softmax outputs are <= 0):
    # tanh(y) = 2 / (1 + exp(-2y)) - 1.  The alternative 1 - 2/(exp(2y)+1)
    # underflows exp(2y) -> 0 and collapses to -1 for very negative y.
    out = 2.0 / (1.0 + tl.exp(-2.0 * logsoft)) - 1.0
    tl.store(Out + row * N + cols, out.to(Out.dtype.element_ty), mask=mask)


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
