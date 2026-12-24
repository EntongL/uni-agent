import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_ge_kernel(X, Y, Out,
                        M, N,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x = tl.load(X + offs_m, mask=offs_m < M, other=0.0)
    y = tl.load(Y + offs_n, mask=offs_n < N, other=0.0)

    cmp = x[:, None] >= y[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, cmp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M = x.numel()
        N = y.numel()
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _meshgrid_ge_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
