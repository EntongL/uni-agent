import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, 0)
    x_shifted = x - x_max
    exp = tl.exp(x_shifted)
    sum_exp = tl.sum(exp, 0)
    log_sum = tl.log(sum_exp)
    out = x_shifted - log_sum - 0.5
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _log_softmax_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
