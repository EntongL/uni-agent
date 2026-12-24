import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(X, Y, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=float("-inf"))
    # SiLU(x) = x * sigmoid(x)
    silu = x * tl.sigmoid(x)
    # numerically stable log_softmax along dim 1
    row_max = tl.max(silu, axis=1)
    shifted = silu - row_max[:, None]
    exp = tl.exp(shifted)
    sum_exp = tl.sum(exp, axis=1)
    logsumexp = row_max[:, None] + tl.log(sum_exp[:, None])
    out = silu - logsumexp
    out = tl.where(mask, out, 0.0)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_log_softmax_kernel[grid](x, y, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
