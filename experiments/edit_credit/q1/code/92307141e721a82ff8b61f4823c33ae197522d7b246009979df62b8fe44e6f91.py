import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice as tld


@triton.jit
def _acos_triu_kernel(X, OUT,
                      M, N,
                      BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    xp = X + offs_m[:, None] * N + offs_n[None, :]
    xv = tl.load(xp, mask=mask)

    av = tld.acos(xv)

    # upper triangle: keep only where column >= row
    upper = (offs_n[None, :] >= offs_m[:, None])
    res = tl.where(upper & mask, av, 0.0)
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _acos_triu_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
