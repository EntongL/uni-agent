import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_glu_kernel(X_ptr, OUT_ptr,
                        M, K_half,
                        BLOCK_M: tl.constexpr, BLOCK_KH: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_kh = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_kh = pid_kh * BLOCK_KH + tl.arange(0, BLOCK_KH)

    # Load first half: x[i, j] for j in [0, K_half)
    # Load second half: x[i, j + K_half) for j in [0, K_half)
    mask_m = offs_m < M
    mask_kh = offs_kh < K_half
    mask_2d = mask_m[:, None] & mask_kh[None, :]

    # First half indices: row i, col j
    ptr_a = X_ptr + offs_m[:, None] * (2 * K_half) + offs_kh[None, :]
    # Second half indices: row i, col j + K_half
    ptr_g = X_ptr + offs_m[:, None] * (2 * K_half) + (offs_kh[None, :] + K_half)

    a = tl.load(ptr_a, mask=mask_2d, other=0.0)
    g = tl.load(ptr_g, mask=mask_2d, other=0.0)

    # sigmoid(a) * sigmoid(sigmoid(g))
    sig_a = tl.sigmoid(a)
    sig_g = tl.sigmoid(g)
    result = sig_a * tl.sigmoid(sig_g)

    out_ptr = OUT_ptr + offs_m[:, None] * K_half + offs_kh[None, :]
    tl.store(out_ptr, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        K_half = K // 2
        out = torch.empty((M, K_half), dtype=x.dtype, device=x.device)

        BLOCK_M = triton.next_power_of_2(max(1, min(64, M)))
        BLOCK_KH = triton.next_power_of_2(max(1, min(64, K_half)))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K_half, BLOCK_KH))
        _sigmoid_glu_kernel[grid](x, out, M, K_half,
                                  BLOCK_M=BLOCK_M, BLOCK_KH=BLOCK_KH)
        return out
