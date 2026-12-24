import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    total = tl.zeros((1,), dtype=X.dtype)
    for i in range(0, M, BLOCK_M):
        for j in range(0, N, BLOCK_N):
            offs_m = i + tl.arange(0, BLOCK_M)
            offs_n = j + tl.arange(0, BLOCK_N)
            mask_m = offs_m < M
            mask_n = offs_n < N
            mask = mask_m[:, None] & mask_n[None, :]
            xv = tl.load(X + offs_m[:, None] * N + offs_n[None, :], other=0.)
            yv = tl.load(Y + offs_m[:, None] * N + offs_n[None, :], other=0.)
            d = xv - yv
            total += tl.sum(d * d)
    dist = tl.sqrt(total)
    pi = 3.141592653589793238462643383279
    xv = pi * dist
    if xv == 0:
        result = 1.0
    else:
        result = tl.sin(xv) / xv
    tl.store(Out, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), dtype=x.dtype, device=x.device)
        M, N = x.shape
        BLOCK_M = 32
        BLOCK_N = 32
        _dist_sinc_kernel[(1,)](x, y, out, M, N, BLOCK_M, BLOCK_N)
        return out