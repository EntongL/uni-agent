import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X_ptr, OUT_ptr,
                    N,
                    EVEN: tl.constexpr,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    if EVEN:
        vals = tl.load(base + offs)
    else:
        vals = tl.load(base + offs, mask=offs < N)
    res = tl.sum(vals, axis=0)
    tl.store(OUT_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x2 = x.view(x.size(0), -1)
        M = x2.size(0)
        N = x2.size(1)
        out = torch.empty((M,), device=x2.device, dtype=x2.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        EVEN = (BLOCK_SIZE == N)
        _row_sum_kernel[(M,)](x2, out, N, EVEN=EVEN, BLOCK_SIZE=BLOCK_SIZE)
        return out
