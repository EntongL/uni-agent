import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, OUT, diag, M, N,
                           BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :])
    # torch.triu(x, d) keeps elements where col >= row + d
    mask = offs_n[None, :] >= (offs_m[:, None] + diag)
    x = tl.where(mask, x, 0.0)
    y = x % 3.0
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], y)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        M, N = x.shape
        y = torch.empty_like(x)
        BM = min(32, triton.next_power_of_2(M))
        BN = min(32, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_remainder_kernel[grid](x, y, self.diagonal, M, N, BM=BM, BN=BN)
        return y
