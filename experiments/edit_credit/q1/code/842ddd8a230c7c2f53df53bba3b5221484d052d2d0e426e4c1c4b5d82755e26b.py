import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_combine(a, b):
    return a * b


@triton.jit
def _logsoftmax_prod_kernel(X, Out, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * K
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(base + offs, mask=mask)
    # numeric-safe logsumexp over the row
    x_safe = tl.where(mask, x, float("-inf"))
    m = tl.max(x_safe, 0)
    em = tl.exp(x_safe - m)
    s = tl.sum(tl.where(mask, em, 0.0), 0)
    lse = m + tl.log(s)
    # log_softmax values: ls[j] = x[j] - lse (actual, typically negative numbers)
    ls = x - lse
    # product over j of ls[j]; padding lanes use multiplicative identity 1
    ls_id = tl.where(mask, ls, 1.0)
    prod = tl.reduce(ls_id, _mul_combine, 0)
    tl.store(Out + row, prod)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        K = x.shape[1]
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _logsoftmax_prod_kernel[(B,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
