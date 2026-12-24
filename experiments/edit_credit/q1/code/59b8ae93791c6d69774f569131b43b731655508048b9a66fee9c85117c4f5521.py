import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    offs_m = i * BM + tl.arange(0, BM)
    offs_n = j * BN + tl.arange(0, BN)
    base = b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    rmask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(X + base, mask=rmask, other=0.0)
    r = tl.maximum(x, 0.0)
    keep = rmask & (offs_n[None, :] <= offs_m[:, None])
    out = tl.where(keep, r, 0.0)
    tl.store(OUT + base, out, mask=rmask)


def _np2(v):
    r = 1
    while r < v:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        if x.numel() == 0:
            return out
        sh = x.shape
        M = sh[-2]
        N = sh[-1]
        batch = x.numel() // (M * N)
        x2d = x.reshape(batch, M, N)
        out2d = out.reshape(batch, M, N)
        BM = _np2(M)
        BN = _np2(N)
        grid = (batch, (M + BM - 1) // BM, (N + BN - 1) // BN)
        _relu_tril_kernel[grid](x2d, out2d, M, N, BM=BM, BN=BN)
        return out
