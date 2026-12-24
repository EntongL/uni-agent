import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_glu_kernel(x1_ptr, x2_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    a = tl.load(x1_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    b = tl.load(x2_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    prod = a * b
    # GLU: split last dim in half, out = first_half * sigmoid(second_half)
    # last dim is N; half = N // 2
    half = N // 2
    # For each row, output width is half. We handle this by computing over the
    # full N and only storing the first half columns.
    # first_half = prod[:, :half], second_half = prod[:, half:]
    # We compute sigmoid of second half and multiply.
    # Since we loaded full N, we need to index appropriately.
    # offs for first half: 0..half-1, second half: half..N-1
    # Our offs_n covers pid_n block. We store only where offs_n < half.
    # second_half value at column c (c < half) is prod at column c + half.
    # Load second half separately.
    offs_n2 = pid_n * BLOCK_N + tl.arange(0, BLOCK_N) + half
    mask_n2 = (offs_n2 < N) & (offs_n < half)
    mask2 = mask_m[:, None] & mask_n2[None, :]
    b2 = tl.load(x2_ptr + offs_m[:, None] * N + offs_n2[None, :], mask=mask2, other=0.0)
    a2 = tl.load(x1_ptr + offs_m[:, None] * N + offs_n2[None, :], mask=mask2, other=0.0)
    prod2 = a2 * b2
    result = prod * tl.sigmoid(prod2)
    store_mask = mask_m[:, None] & (offs_n < half)[None, :]
    tl.store(out_ptr + offs_m[:, None] * half + offs_n[None, :], result, mask=store_mask)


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
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(half, BLOCK_N),)
        _mul_glu_kernel[grid](x1, x2, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
