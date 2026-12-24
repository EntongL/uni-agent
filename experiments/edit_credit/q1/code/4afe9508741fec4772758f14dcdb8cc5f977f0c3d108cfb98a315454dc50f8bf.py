import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_pow2_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    shifted = x - x_max
    exp = tl.exp(shifted)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = shifted - tl.log(sum_exp)
    result = log_softmax * log_softmax
    tl.store(out_ptr + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        rows = x.shape[0]
        n = x.shape[1]
        BLOCK_N = triton.next_power_of_2(n)
        _logsoftmax_pow2_kernel[(rows,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
