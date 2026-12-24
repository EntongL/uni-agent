import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_glu_kernel(X_ptr, OUT_ptr,
                        M, N_half,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """
    X has shape (M, 2*N_half).
    Step 1: s = sigmoid(X)
    Step 2: GLU: out = s[:, :N_half] * sigmoid(s[:, N_half:])
    OUT has shape (M, N_half).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Masks for boundary
    mask_m = offs_m < M
    mask_n = offs_n < N_half
    mask = mask_m[:, None] & mask_n[None, :]

    # Load first half: X[offs_m, offs_n]
    x1_ptrs = X_ptr + offs_m[:, None] * (2 * N_half) + offs_n[None, :]
    x1 = tl.load(x1_ptrs, mask=mask, other=0.0)

    # Load second half: X[offs_m, N_half + offs_n]
    x2_ptrs = X_ptr + offs_m[:, None] * (2 * N_half) + (N_half + offs_n)[None, :]
    x2 = tl.load(x2_ptrs, mask=mask, other=0.0)

    # Step 1: sigmoid
    s1 = tl.sigmoid(x1)
    s2 = tl.sigmoid(x2)

    # Step 2: GLU: s1 * sigmoid(s2)
    out = s1 * tl.sigmoid(s2)

    # Store
    out_ptrs = OUT_ptr + offs_m[:, None] * N_half + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        N_half = N // 2
        out = torch.empty((M, N_half), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        BLOCK_N = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N_half, BLOCK_N))
        _sigmoid_glu_kernel[grid](x, out, M, N_half,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
