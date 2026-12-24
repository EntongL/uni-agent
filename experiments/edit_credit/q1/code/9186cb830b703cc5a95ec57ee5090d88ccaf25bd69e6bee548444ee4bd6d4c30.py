import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(X, Y,
                             M, N,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = offs_m < M
    col_mask = offs_n < N
    mask = row_mask[:, None] & col_mask[None, :]

    base = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(base, mask=mask, other=float("-inf"))

    # SiLU: x * sigmoid(x)
    silu = x * tl.sigmoid(x)

    # log-softmax along dim=1 (N axis), max-stable: silu - max - log(sum(exp(silu-max)))
    rowmax = tl.max(silu, axis=1)
    e = tl.exp(silu - rowmax[:, None])
    lse = tl.log(tl.sum(e, axis=1))
    out = silu - rowmax[:, None] - lse[:, None]
    out = tl.where(row_mask[:, None], out, 0.0)

    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_N = 16
        while (BLOCK_N < N) and (BLOCK_N * 2 <= 1024):
            BLOCK_N *= 2
        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_log_softmax_kernel[grid](x, y, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
