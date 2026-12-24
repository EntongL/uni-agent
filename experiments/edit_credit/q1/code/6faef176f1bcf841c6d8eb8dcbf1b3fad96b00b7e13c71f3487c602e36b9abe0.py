import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_add_kernel(X, DETACH, TRIL, OUT,
                     M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK_M
    col0 = tl.program_id(1) * BLOCK_N
    rm = row0 + tl.arange(0, BLOCK_M)
    cn = col0 + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < M) & (cn[None, :] < N)
    xptr = X + rm[:, None] * N + cn[None, :]
    x = tl.load(xptr, mask=mask, other=0.0)
    # tril: keep where row >= col
    tril_mask = (rm[:, None] >= cn[None, :]) & mask
    x = tl.where(rm[:, None] >= cn[None, :], x, 0.0)
    dptr = DETACH + rm[:, None] * N + cn[None, :]
    d = tl.load(dptr, mask=mask, other=0.0)
    tptr = TRIL + rm[:, None] * N + cn[None, :]
    t = tl.load(tptr, mask=mask, other=0.0)
    out = x + d + t
    optr = OUT + rm[:, None] * N + cn[None, :]
    tl.store(optr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, detach_shape, tril_shape):
        super().__init__()
        self.detach = nn.Parameter(torch.randn(detach_shape))
        self.tril = nn.Parameter(torch.randn(tril_shape))

    def forward(self, x):
        x = torch.detach(x)
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_add_kernel[grid](x, self.detach, self.tril, out, M, N,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
