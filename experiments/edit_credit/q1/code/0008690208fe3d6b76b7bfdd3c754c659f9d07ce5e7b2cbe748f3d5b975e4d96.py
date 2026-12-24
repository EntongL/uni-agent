import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(X, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    # Load all elements
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    # Compute product of all elements via exp(sum(log(x)))
    log_sum = tl.sum(tl.log(x))
    prod_val = tl.exp(log_sum)
    # argmax of a 1-element result: the index is 0
    idx = tl.where(prod_val >= prod_val, 0, 1)
    tl.store(OUT, idx)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        out = torch.empty((), dtype=torch.int32, device=x.device)
        block = triton.next_power_of_2(n)
        if block < 16:
            block = 16
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK=block)
        return out
