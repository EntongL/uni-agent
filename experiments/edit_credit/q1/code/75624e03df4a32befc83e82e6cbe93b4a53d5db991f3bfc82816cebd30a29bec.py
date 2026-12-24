import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowsum_kernel(X, OUT,
                   M, N,
                   BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    # loop over the row in tiles of BLOCK_N, reducing partial chunks into scalar-free acc
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        val = tl.load(base + offs, mask=mask, other=0.0)
        acc += val
    s = tl.sum(acc)
    # second reduction not needed; but acc is vector, sum reduces to scalar
    tl.store(OUT + row, s)


@triton.jit
def _rowsum_kernel2(X, OUT,
                    N,
                    BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    s = tl.zeros((), dtype=X.dtype.element_ty)
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        val = tl.load(base + offs, mask=mask, other=0.0)
        s += tl.sum(val)
    tl.store(OUT + row, s)


def _next_pow2(v):
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.size(0), x.size(1) if x.dim() > 1 else x.numel()
        # flatten trailing dims into a single feature axis, matching x.view(x.size(0), -1)
        if x.dim() > 2:
            x2 = x.view(x.size(0), -1)
        else:
            x2 = x
        N = x2.size(1)
        out = torch.empty((M,), device=x2.device, dtype=x2.dtype)
        BLOCK_N = _next_pow2(min(N, 1024))
        _rowsum_kernel2[(M,)](x2, out, N, BLOCK_N=BLOCK_N)
        return out
