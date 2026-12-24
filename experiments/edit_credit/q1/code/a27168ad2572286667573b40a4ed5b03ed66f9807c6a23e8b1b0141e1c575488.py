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
    shifted = x - x_max
    exp = tl.exp(shifted)
    log_sum = tl.log(tl.sum(exp, axis=0))
    log_softmax = shifted - log_sum
    out = log_softmax * log_softmax
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[-1]
        rows = x.numel() // n
        grid = (rows,)
        _logsoftmax_pow_kernel[grid](x, out, n, BLOCK_N=triton.next_power_of_2(n))
        return out
