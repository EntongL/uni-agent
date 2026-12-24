import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowprod_kernel(X1, X2, OUT, K):
    row = tl.program_id(0)
    p = 1.0
    for i in range(K):
        a = tl.load(X1 + row * K + i)
        b = tl.load(X2 + row * K + i)
        p = p * (a - b)
    tl.store(OUT + row, p)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, K = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        _rowprod_kernel[(M,)](x1, x2, out, K)
        return out
