import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_combine(a, b):
    return a * b


@triton.jit
def _logsoftmax_prod_kernel(Xptr, Optr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = Xptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    # logsumexp over the row
    xmax = tl.max(x, 0)
    exps = tl.exp(x - xmax)
    s = tl.sum(tl.where(mask, exps, 0.0), 0)
    lse = xmax + tl.log(s)
    # log_softmax values
    ls = x - lse
    # mask invalid lanes to 1 for product
    ls_m = tl.where(mask, ls, 1.0)
    prod = tl.reduce(ls_m, 0, _mul_combine)
    tl.store(Optr + row, prod)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        O = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_prod_kernel[(B,)](x, O, N, BLOCK_SIZE=BLOCK_SIZE)
        return O
