import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_glu_kernel(
    x_ptr, out_ptr,
    M, N_half,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    x has shape (M, 2*N_half).
    out has shape (M, N_half).

    For each output element (i, j):
      s1 = sigmoid(x[i, j])
      s2 = sigmoid(x[i, j + N_half])
      out[i, j] = s1 * sigmoid(s2)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Load x[i, j] and x[i, j + N_half]
    x1_ptrs = x_ptr + offs_m[:, None] * (2 * N_half) + offs_n[None, :]
    x2_ptrs = x_ptr + offs_m[:, None] * (2 * N_half) + (offs_n[None, :] + N_half)

    mask_m = offs_m < M
    mask_n = offs_n < N_half
    mask = mask_m[:, None] & mask_n[None, :]

    x1 = tl.load(x1_ptrs, mask=mask, other=0.0)
    x2 = tl.load(x2_ptrs, mask=mask, other=0.0)

    # sigmoid
    s1 = tl.sigmoid(x1)
    s2_sigmoided = tl.sigmoid(x2)
    # GLU: s1 * sigmoid(s2) but s2 is already sigmoid(x2), so we need sigmoid(sigmoid(x2))
    # Wait: the reference does sigmoid(x) first, THEN GLU.
    # GLU splits the sigmoid(x) into two halves and does a * sigmoid(b)
    # So: a = sigmoid(x[i,j]), b = sigmoid(x[i,j+N_half])
    # out = a * sigmoid(b) = sigmoid(x[i,j]) * sigmoid(sigmoid(x[i,j+N_half]))
    out = s1 * tl.sigmoid(s2_sigmoided)

    out_ptrs = out_ptr + offs_m[:, None] * N_half + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        N_half = N // 2
        out = torch.empty((M, N_half), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N_half), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N_half, BLOCK_N))
        _sigmoid_glu_kernel[grid](x, out, M, N_half, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
