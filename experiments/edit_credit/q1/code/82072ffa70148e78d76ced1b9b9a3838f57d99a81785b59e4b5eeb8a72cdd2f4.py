import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_glu_kernel(
    X_ptr, OUT_ptr,
    M, K_half,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    # Load first half: x[m, k] and second half: x[m, k + K_half]
    # Input shape is (M, 2*K_half), row-major
    x1_ptrs = X_ptr + rm[:, None] * (2 * K_half) + rk[None, :]
    x2_ptrs = X_ptr + rm[:, None] * (2 * K_half) + (rk[None, :] + K_half)

    mask_m = rm < M
    mask_k = rk < K_half
    mask = mask_m[:, None] & mask_k[None, :]

    x1 = tl.load(x1_ptrs, mask=mask, other=0.0)
    x2 = tl.load(x2_ptrs, mask=mask, other=0.0)

    # Step 1: sigmoid on entire input
    s1 = tl.sigmoid(x1)
    s2 = tl.sigmoid(x2)

    # Step 2: GLU(s) = s1 * sigmoid(s2)
    out = s1 * tl.sigmoid(s2)

    out_ptrs = OUT_ptr + rm[:, None] * K_half + rk[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        K_half = K // 2
        out = torch.empty((M, K_half), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K_half, BLOCK_K))
        _sigmoid_glu_kernel[grid](x, out, M, K_half, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
