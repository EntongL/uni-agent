import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, M, N):
    row = tl.program_id(0)
    if row >= M:
        return
    i = tl.arange(0, 256)
    v = tl.load(X1 + row * N + i, mask=i < N, other=1.0)
    w = tl.load(X2 + row * N + i, mask=i < N, other=1.0)
    v = v - w
    a = tl.reshape(v, (32, 8))
    b = tl.reshape(a, (8, 32))
    v = a * b
    tl.store(OUT + row, tl.sum(v, axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M = x1.shape[0]
        N = x1.shape[1]
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        _prod_kernel[(M,)](x1, x2, out, M, N)
        return out
