import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, OUT, M, N,
                  BM: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    offs_m = i * BM + tl.arange(0, BM)
    offs_n = j * BN + tl.arange(0, BN)
    lin = b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    probe = (b + 1000.0).to(X.dtype.element_ty)
    # scalar broadcast: constant across the whole tile
    tl.store(OUT + lin, probe)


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
        BM = 8
        BN = 8
        grid = (batch, (M + BM - 1) // BM, (N + BN - 1) // BN)
        _probe_kernel[grid](x2d, out2d, M, N, BM=BM, BN=BN)
        return out
