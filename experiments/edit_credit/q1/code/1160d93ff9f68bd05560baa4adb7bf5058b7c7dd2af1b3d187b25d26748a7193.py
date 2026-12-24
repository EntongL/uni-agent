import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(X, OUT, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    prod = tl.exp(tl.sum(tl.log(x)))
    row = tl.reshape(tl.full((1, 1), prod, dtype=tl.float32), (1, 1))
    result = tl.argmax(row, axis=1)
    tl.store(OUT, tl.reshape(result, ()))


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((), dtype=torch.int64, device=x.device)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
