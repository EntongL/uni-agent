import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(X, OUT, N, BLOCK: tl.constexpr):
    logsum = tl.zeros((1,), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(X + offs, mask=mask, other=1.0)
        logsum = logsum + tl.sum(tl.log(vals), axis=0)
    # product = exp(sum(log(x))); argmax of a scalar is always 0
    prod = tl.exp(logsum)
    tl.store(OUT, tl.full((1,), 0, dtype=tl.int64))


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty(1, dtype=torch.int64, device=x.device)
        n = x.numel()
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK=256)
        return out
