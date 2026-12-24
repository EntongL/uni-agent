import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, OTHER, OUT,
                     D: tl.constexpr,
                     MN: tl.constexpr,
                     BLKN: tl.constexpr):
    # X: (B, D, M, N) float32 contiguous, OTHER: (M, N) float32, OUT: (B, M, N) float32
    # x[b,d,m,n] flat = b*(D*MN) + d*MN + mn,  mn = m*N + n in [0, MN)
    #
    # Reference semantics (value conversions, NOT bitcasts):
    #   p  = prod over d of x[b,d,mn]            (float32)
    #   ai = p.to(int64)                          (truncate toward zero)
    #   bi = other[mn].to(int64)
    #   r  = ai ^ bi                              (int64)
    #   out = r.to(float32)
    b = tl.program_id(0)
    pid = tl.program_id(1)
    off = tl.arange(0, BLKN)
    mn = pid * BLKN + off
    base = b * (D * MN) + mn
    acc = tl.load(X + base)
    for d in tl.static_range(1, D):
        acc *= tl.load(X + base + d * MN)
    ai = acc.to(tl.int64)
    bi = tl.load(OTHER + mn).to(tl.int64)
    r = ai ^ bi
    of = r.to(tl.float32)
    tl.store(OUT + b * MN + mn, of)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, D, M, N = x.shape
        MN = M * N
        other = self.other.reshape(M, N).contiguous()
        out = torch.empty((B, 1, M, N), dtype=x.dtype, device=x.device)
        BLKN = 1024
        grid = (B, MN // BLKN)
        _prod_xor_kernel[grid](x, other, out, D=D, MN=MN, BLKN=BLKN)
        return out
