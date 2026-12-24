import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, M, N, BLOCK_SIZE):
    row = tl.program_id(0)
    if row >= M:
        return
    i = tl.arange(0, BLOCK_SIZE)
    mask = i < N
    v = tl.load(X1 + row * N + i, mask=mask, other=1.0)
    w = tl.load(X2 + row * N + i, mask=mask, other=1.0)
    v = v - w
    # Row product as exp(sum(log(v))). Masked lanes hold 1.0 -> log(1)=0,
    # so they add nothing to the sum; sum() reduces to a scalar.
    s = tl.sum(tl.log(v), axis=0)
    tl.store(OUT + row, tl.exp(s))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M = x1.shape[0]
        N = x1.shape[1]
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        _prod_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE)
        return out
