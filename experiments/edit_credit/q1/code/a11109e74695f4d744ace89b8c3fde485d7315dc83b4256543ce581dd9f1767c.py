import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_transpose_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # X is [M, N] contiguous. OUT is [N, M]. OUT[i, j] = log1p(X[j, i]).
    # pid_i indexes OUT row i (0..N-1); pid_j indexes OUT col j (0..M-1).
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_i = pid_i * BM + tl.arange(0, BM)   # OUT row / X col
    offs_j = pid_j * BN + tl.arange(0, BN)   # OUT col / X row
    mask_i = offs_i < N
    mask_j = offs_j < M
    # gather X[j, i] for each OUT element (i, j): scalar X[j*N + i]
    # Build 2D tile T[i, j] = X[j, i]
    # X address for element (i,j) = j*N + i
    addr = offs_j[:, None] * N + offs_i[None, :]  # shape [BN, BM]
    mask2d = mask_j[:, None] & mask_i[None, :]
    xv = tl.load(X + addr, mask=mask2d)           # [BN, BM] = [j, i]
    yv = tl.log1p(xv)                             # [BN, BM]
    # OUT element (i, j) at address i*M + j ; tile shape [BM, BN] = [i, j]
    oaddr = offs_i[:, None] * M + offs_j[None, :]
    omask = mask_i[:, None] & mask_j[None, :]
    tl.store(OUT + oaddr, tl.trans(yv), mask=omask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape  # X is [M, N]; OUT is [N, M]
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BM = min(triton.next_power_of_2(N), 64)
        BN = min(triton.next_power_of_2(M), 64)
        grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
        _log1p_transpose_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
