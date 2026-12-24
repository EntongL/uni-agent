import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_flip_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # output[i][j] = floor(input[M-1-i][N-1-j])
    src_m = (M - 1) - rm
    src_n = (N - 1) - rn

    mask = (rm < M)[:, None] & (rn < N)[None, :]
    xptr = X + src_m[:, None] * N + src_n[None, :]
    val = tl.load(xptr, mask=mask)
    val = tl.floor(val)

    optr = OUT + rm[:, None] * N + rn[None, :]
    tl.store(optr, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _floor_flip_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
