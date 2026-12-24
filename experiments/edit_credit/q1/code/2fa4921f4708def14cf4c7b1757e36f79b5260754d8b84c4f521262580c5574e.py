import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    nb = tl.program_id(1)

    m = tl.arange(0, BM)
    n = nb * BN + tl.arange(0, BN)
    offs = b * (M * N) + m[:, None] * N + n[None, :]

    mask = (m[:, None] < M) & (n[None, :] < N)
    x = tl.load(X + offs, mask=mask)
    y = tl.erf(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, M, N = x.shape
        y = torch.empty_like(x)

        grid = (B, (N + 63) // 64)
        _erf_any_kernel[grid](x, y, M, N, BM=128, BN=64)
        return y
