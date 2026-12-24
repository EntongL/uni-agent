import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_add_kernel(X, OUT, M, N, ADD,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    x = x + ADD
    triu_mask = offs_m[:, None] <= offs_n[None, :]
    out = tl.where(triu_mask, x, 0.0)
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, addition_value):
        super().__init__()
        self.addition_value = addition_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_add_kernel[grid](x, out, M, N, self.addition_value,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
