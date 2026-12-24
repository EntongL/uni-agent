import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, Y, M, N, DIAG, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    off = rm[:, None] * N + rn[None, :]
    x = tl.load(X + off, mask=mask, other=0.0)
    triu_mask = (rm[:, None] + DIAG) <= rn[None, :]
    v = tl.where(triu_mask, x, 0.0)
    # torch.remainder: result always in [0, divisor), sign of divisor (3)
    r = tl.fmod(v, 3.0)
    r = tl.where(r < 0.0, r + 3.0, r)
    tl.store(Y + off, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_remainder_kernel[grid](
            x, out, M, N, float(self.diagonal),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
