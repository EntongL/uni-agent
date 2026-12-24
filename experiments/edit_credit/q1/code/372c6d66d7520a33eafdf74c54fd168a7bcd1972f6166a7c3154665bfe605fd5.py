import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_glu_kernel(x1_ptr, x2_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    half = N // 2
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < half
    mask = mask_m[:, None] & mask_n[None, :]
    a1 = tl.load(x1_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    b1 = tl.load(x2_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    a2 = tl.load(x1_ptr + offs_m[:, None] * N + (offs_n[None, :] + half), mask=mask, other=0.0)
    b2 = tl.load(x2_ptr + offs_m[:, None] * N + (offs_n[None, :] + half), mask=mask, other=0.0)
    prod1 = a1 * b1
    prod2 = a2 * b2
    result = prod1 * tl.sigmoid(prod2)
    tl.store(out_ptr + offs_m[:, None] * half + offs_n[None, :], result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        half = N // 2
        out = torch.empty((M, half), dtype=x1.dtype, device=x1.device)
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M),)
        _mul_glu_kernel[grid](x1, x2, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
