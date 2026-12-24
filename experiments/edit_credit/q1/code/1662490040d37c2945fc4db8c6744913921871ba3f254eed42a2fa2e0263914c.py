import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, OTHER, OUT,
                     D: tl.constexpr,
                     BLKN: tl.constexpr):
    # X: (B, D, M, N) float32, OTHER: (1, M, N) float32, OUT: (B, 1, M, N) float32
    b = tl.program_id(0)
    pid = tl.program_id(1)
    off = tl.arange(0, BLKN)
    d_off = tl.arange(0, D)
    xb = X + b * D * BLKN
    other_off = pid * BLKN + off
    acc = tl.load(xb + d_off * BLKN + other_off)
    for d in tl.static_range(1, D):
        acc *= tl.load(xb + d * BLKN + other_off)
    ai = acc.to(tl.int32, bitcast=True)
    bi = tl.load(OTHER + other_off).to(tl.int32, bitcast=True)
    r = ai ^ bi
    of = r.to(tl.float32, bitcast=True)
    tl.store(OUT + b * BLKN + other_off, of)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, D, M, N = x.shape
        other = self.other.reshape(1, M, N)
        out = torch.empty((B, 1, M, N), dtype=x.dtype, device=x.device)
        BLKN = M * N
        _prod_xor_kernel[(B, BLKN // 1024)](x, other, out, D=D, BLKN=1024)
        return out
