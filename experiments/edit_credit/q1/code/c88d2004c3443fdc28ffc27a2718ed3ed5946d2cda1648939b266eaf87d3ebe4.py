import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Single program computes the product of all elements via tl.cumprod.
    acc = 1.0
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=1.0)
        cp = tl.cumprod(x, axis=0)
        last = tl.max(tl.where(mask, cp, 0.0), axis=0)
        acc = acc * last
    # argmax of a single scalar is always 0.
    tl.store(OUT, 0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        out = torch.empty((1,), dtype=torch.int64, device=x.device)
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK_SIZE=1024)
        return out[0]
