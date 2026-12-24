import torch
import triton
import triton.language as tl


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def _ceil_prod_kernel(X, Y, N, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * K
    out = Y + row
    acc = tl.full((1,), 1.0, tl.float32)
    for start in range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        vals = tl.load(base + offs, mask=mask, other=1.0)
        vals = tl.ceil(vals)
        vals = tl.where(mask, vals, 1.0)
        prod = tl.reduce(vals, 0, _mul, 1.0)
        acc = acc * prod
    tl.store(out + tl.arange(0, 1), acc)


def _ceil_prod(x):
    x = x.contiguous()
    N, K = x.shape
    y = torch.empty((N, 1), dtype=x.dtype, device=x.device)
    BLOCK_SIZE = 128
    _ceil_prod_kernel[(N,)](x, y, N, K, BLOCK_SIZE=BLOCK_SIZE)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return _ceil_prod(x)
