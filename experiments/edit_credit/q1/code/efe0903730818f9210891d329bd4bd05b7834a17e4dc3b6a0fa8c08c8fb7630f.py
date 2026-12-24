import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_glu_kernel(
    X_ptr, OUT_ptr,
    M, N,  # N is the full last-dim size (even), output last-dim = N//2
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,  # block size for half of N
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Load first half: x[i, j] for j in [0, N//2)
    x1_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask_m = offs_m < M
    mask_n = offs_n < N // 2
    mask = mask_m[:, None] & mask_n[None, :]

    x1 = tl.load(x1_ptrs, mask=mask, other=0.0)

    # Load second half: x[i, j + N//2]
    x2_ptrs = X_ptr + offs_m[:, None] * N + (offs_n[None, :] + N // 2)
    x2 = tl.load(x2_ptrs, mask=mask, other=0.0)

    # sigmoid(x1) * sigmoid(sigmoid(x2))
    sx1 = tl.sigmoid(x1)
    sx2 = tl.sigmoid(x2)
    ssx2 = tl.sigmoid(sx2)

    out = sx1 * ssx2

    out_ptrs = OUT_ptr + offs_m[:, None] * (N // 2) + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, N // 2), dtype=x.dtype, device=x.device)

        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N // 2), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N // 2, BLOCK_N))
        _sigmoid_glu_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
