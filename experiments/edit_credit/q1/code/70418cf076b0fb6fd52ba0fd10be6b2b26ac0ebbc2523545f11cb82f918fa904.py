import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_glu_kernel(X_ptr, OUT_ptr,
                     M, N,  # N is the full last-dim size (even), output last-dim = N//2
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    half_N = N // 2

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Load first half and second half, apply ceil
    x1_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x2_ptrs = X_ptr + offs_m[:, None] * N + (half_N + offs_n)[None, :]

    mask_m = (offs_m[:, None] < M)
    mask_n = (offs_n[None, :] < half_N)
    mask = mask_m & mask_n

    x1 = tl.load(x1_ptrs, mask=mask, other=0.0)
    x2 = tl.load(x2_ptrs, mask=mask, other=0.0)

    x1 = tl.ceil(x1)
    x2 = tl.ceil(x2)

    # GLU: x1 * sigmoid(x2)
    sig = tl.sigmoid(x2)
    out = x1 * sig

    out_ptrs = OUT_ptr + offs_m[:, None] * half_N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        half_N = N // 2
        out = torch.empty((M, half_N), device=x.device, dtype=x.dtype)

        BLOCK_M = triton.next_power_of_2(max(1, M))
        BLOCK_N = triton.next_power_of_2(max(1, half_N))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(half_N, BLOCK_N))
        _ceil_glu_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
