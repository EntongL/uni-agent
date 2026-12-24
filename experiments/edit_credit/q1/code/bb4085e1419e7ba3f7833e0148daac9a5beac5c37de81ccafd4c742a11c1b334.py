import torch
import torch.nn as nn
import triton
import triton.language as tl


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
    # padding lanes use multiplicative identity 1 so they do not alter the product
    ls_id = tl.where(mask, ls, 1.0)
    # inclusive cumulative product; the final lane equals the full row product
    cp = tl.cumprod(ls_id, 0)
    last = (offs == (BLOCK_SIZE - 1)).to(cp.dtype)
    prod = tl.sum(cp * last, 0)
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
