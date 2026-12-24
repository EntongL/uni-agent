import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_glu_kernel(
    x_ptr, out_ptr,
    M, N,          # x is (M, N); out is (M, N//2)
    HALF,          # N // 2
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < HALF
    mask = mask_m[:, None] & mask_n[None, :]

    # a = ceil(x[m, n])  ; b = ceil(x[m, n + HALF])
    a_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    b_ptrs = x_ptr + offs_m[:, None] * N + (offs_n[None, :] + HALF)

    a = tl.load(a_ptrs, mask=mask, other=0.0)
    b = tl.load(b_ptrs, mask=mask, other=0.0)

    a_c = tl.ceil(a)
    b_c = tl.ceil(b)

    # sigmoid(b_c) = 1 / (1 + exp(-b_c))
    sig = 1.0 / (1.0 + tl.exp(-b_c))

    res = a_c * sig

    out_ptrs = out_ptr + offs_m[:, None] * HALF + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        HALF = N // 2
        out = torch.empty((M, HALF), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(HALF, BLOCK_N))
        _ceil_glu_kernel[grid](x, out, M, N, HALF, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
