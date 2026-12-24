import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_isinf_kernel(X, OUT,
                      M, N_half,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N_half
    mask = mask_m[:, None] & mask_n[None, :]

    # GLU splits last dim in half: left at col n, right at col n + N_half
    left_ptrs = X + offs_m[:, None] * (2 * N_half) + offs_n[None, :]
    right_ptrs = X + offs_m[:, None] * (2 * N_half) + (offs_n[None, :] + N_half)

    left = tl.load(left_ptrs, mask=mask, other=0.0)
    right = tl.load(right_ptrs, mask=mask, other=0.0)

    sig = tl.sigmoid(right)
    prod = left * sig

    out_val = tl.isinf(prod)
    out_ptrs = OUT + offs_m[:, None] * N_half + offs_n[None, :]
    tl.store(out_ptrs, out_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        N_half = N // 2
        out = torch.empty((M, N_half), device=x.device, dtype=torch.bool)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N_half, BLOCK_N))
        _glu_isinf_kernel[grid](x, out, M, N_half,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
