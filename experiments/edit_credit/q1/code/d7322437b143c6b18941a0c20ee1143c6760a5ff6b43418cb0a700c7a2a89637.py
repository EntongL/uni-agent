import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel_v2(X, Out, M, N, BLOCK_N: tl.constexpr):
    # log-softmax over the last dim, then tanh.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf')).to(tl.float32)
    xmax = tl.max(x, axis=0)
    lse = xmax + tl.log(tl.sum(tl.math.exp(x - xmax), axis=0))
    logsoft = x - lse
    out = 1.0 - 2.0 / (tl.math.exp(2.0 * logsoft) + 1.0)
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
        _logsoftmax_tanh_kernel_v2[(M,)](x2, out, M, N, BLOCK_N=BLOCK_N)
        return out.reshape(shape)
