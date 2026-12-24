import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_glu_kernel(X_ptr, OUT_ptr,
                        M, K_half,
                        BLOCK_M: tl.constexpr, BLOCK_KH: tl.constexpr):
    """
    X has shape (M, 2*K_half).
    OUT has shape (M, K_half).
    OUT[i, j] = sigmoid(X[i, j]) * sigmoid(sigmoid(X[i, j + K_half]))
    """
    pid_m = tl.program_id(0)
    pid_kh = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_kh = pid_kh * BLOCK_KH + tl.arange(0, BLOCK_KH)

    # Load first half: X[i, j] for j in [0, K_half)
    x1_ptrs = X_ptr + offs_m[:, None] * (2 * K_half) + offs_kh[None, :]
    mask_m = offs_m < M
    mask_kh = offs_kh < K_half
    mask = mask_m[:, None] & mask_kh[None, :]

    x1 = tl.load(x1_ptrs, mask=mask, other=0.0)

    # Load second half: X[i, j + K_half]
    x2_ptrs = X_ptr + offs_m[:, None] * (2 * K_half) + (offs_kh[None, :] + K_half)
    x2 = tl.load(x2_ptrs, mask=mask, other=0.0)

    # sigmoid(x1) * sigmoid(sigmoid(x2))
    s1 = tl.sigmoid(x1)
    s2 = tl.sigmoid(x2)
    out = s1 * tl.sigmoid(s2)

    out_ptrs = OUT_ptr + offs_m[:, None] * K_half + offs_kh[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, K = x.shape
        K_half = K // 2
        out = torch.empty((M, K_half), device=x.device, dtype=x.dtype)

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_KH = triton.next_power_of_2(K_half)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K_half, BLOCK_KH))
        _sigmoid_glu_kernel[grid](x, out, M, K_half,
                                  BLOCK_M=BLOCK_M, BLOCK_KH=BLOCK_KH)
        return out
