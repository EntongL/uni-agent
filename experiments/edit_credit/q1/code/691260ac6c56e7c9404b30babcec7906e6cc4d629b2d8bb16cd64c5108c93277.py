import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _fused_hardsigmoid_hardtanh_logsumexp(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    # Each program handles one row (or a tile of rows)
    row_start = pid_m * BLOCK_M
    offs_m = row_start + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load tile of shape (BLOCK_M, BLOCK_N)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask_2d, other=float('-inf'))

    # hardsigmoid: clamp(x * (1/6) + 0.5, 0, 1)
    x = x * (1.0 / 6.0) + 0.5
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, 1.0)
    # hardtanh: clamp(x, 1, 6)
    x = tl.maximum(x, 1.0)
    x = tl.minimum(x, 6.0)

    # logsumexp along dim=1 (N axis)
    m = tl.max(x, axis=1)
    safe_m = tl.where(m == float('-inf'), 0.0, m)
    exp_shifted = tl.exp(x - safe_m[:, None])
    # Zero out masked columns
    exp_shifted = tl.where(mask_n[None, :], exp_shifted, 0.0)
    s = tl.sum(exp_shifted, axis=1)
    result = tl.where(m == float('-inf'), float('-inf'), tl.log(s) + m)

    # Store result: shape (BLOCK_M,)
    out_mask = mask_m
    tl.store(OUT + offs_m, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.alpha = 1
        self.beta = 6
        self.M = size[0]
        self.N = size[1]

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 1
        grid = (triton.cdiv(M, BLOCK_M),)
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        _fused_hardsigmoid_hardtanh_logsumexp[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
