import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(X, Y, OUT, M, N,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    xv = tl.load(X + offs_m, mask=mask_m, other=0.0)
    yv = tl.load(Y + offs_n, mask=mask_n, other=0.0)
    combined = xv[:, None] + yv[None, :]
    out = tl.sigmoid(combined)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask)


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        M = x.shape[0]
        N = y.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 32
        BN = 64
        grid = (_cdiv(M, BM), _cdiv(N, BN))
        _meshgrid_sigmoid_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
