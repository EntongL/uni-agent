import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, OUT, N, BLOCK: tl.constexpr):
    acc = tl.full([1], 1.0, dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        x = tl.load(X + idx, mask=idx < N, other=1.0)
        acc = acc * tl.prod(x)
    tl.store(OUT, acc)


@triton.jit
def _argmax_scalar_kernel(P, OUT):
    val = tl.load(P)
    # single element argmax is always 0
    tl.store(OUT, tl.full([1], 0, dtype=tl.int64))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        prod_out = torch.empty(1, device=x.device, dtype=torch.float32)
        BLOCK = 128
        _prod_kernel[(1,)](x, prod_out, n, BLOCK=BLOCK)
        out = torch.empty(1, device=x.device, dtype=torch.int64)
        _argmax_scalar_kernel[(1,)](prod_out, out)
        return out
