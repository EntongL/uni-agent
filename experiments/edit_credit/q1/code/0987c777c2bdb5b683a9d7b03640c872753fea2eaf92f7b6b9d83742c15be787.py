import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(X, OUT, M, N,
                      BM: tl.constexpr, BN: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    offs_m = i * BM + tl.arange(0, BM)
    offs_n = j * BN + tl.arange(0, BN)
    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs)
    relu = tl.maximum(x, 0.0)
    mask = (offs_n[None, :] >= offs_m[:, None])
    out = tl.where(mask, relu, 0.0)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out)


def _next_pow2(x):
    r = 1
    while r < x:
        r <<= 1
    return r


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        if x.numel() == 0:
            return out
        shape = x.shape
        M = shape[-2]
        N = shape[-1]
        batch = x.numel() // (M * N)
        x2d = x.reshape(batch, M, N)
        out2d = out.reshape(batch, M, N)
        BM = _next_pow2(M)
        BN = _next_pow2(N)
        grid = (batch, (M + BM - 1) // BM, (N + BN - 1) // BN)
        _relu_tril_kernel[grid](x2d, out2d, M, N, BM=BM, BN=BN)
        return out
