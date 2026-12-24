import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_combine(a, b):
    return a * b


@triton.jit
def _logsoftmax_prod_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    x_safe = tl.where(mask, x, float('-inf'))
    m = tl.max(x_safe, 0)
    e = tl.exp(tl.where(mask, x - m, float('-inf')))
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    log_s = tl.log(s)
    ls = x - m - log_s
    ls = tl.where(mask, ls, 1.0)
    prod_val = tl.reduce(ls, 0, _mul_combine)
    tl.store(Out + row, prod_val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_prod_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
