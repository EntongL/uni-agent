import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs = offs_m[:, None] * N + offs_n[None, :]
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # SiLU: x * sigmoid(x)
    silu = x * tl.sigmoid(x)
    silu = tl.where(mask, silu, float("-inf"))
    # log_softmax over dim=1 (the N axis, axis=1)
    m = tl.max(silu, axis=1)
    m = tl.where(tl.sum(tl.where(mask, 1.0, 0.0), axis=1) > 0, m, 0.0)
    e = tl.exp(silu - m[:, None])
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=1)
    s = tl.where(s == 0.0, 1.0, s)
    logsoftmax = silu - m[:, None] - tl.log(s)[:, None]
    tl.store(out_ptr + offs, logsoftmax, mask=mask)


def _run(x):
    M, N = x.shape
    out = torch.empty_like(x)
    BLOCK_M = 16
    BLOCK_N = 16
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _silu_log_softmax_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _run(x)
