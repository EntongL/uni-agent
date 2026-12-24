import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowprod_kernel(X1, X2, OUT, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base1 = X1 + row * K + offs
    base2 = X2 + row * K + offs
    a = tl.load(base1)
    b = tl.load(base2)
    d = a - b
    p = tl.prod(d)
    tl.store(OUT + row, p)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, K = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _rowprod_kernel[(M,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
