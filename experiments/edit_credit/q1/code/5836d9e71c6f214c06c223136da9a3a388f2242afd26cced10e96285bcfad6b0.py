import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_kernel(X_ptr, BIAS_ptr, OUT_ptr,
                         M, K, HW,
                         BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_hw = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    # X shape: (M, 2*K, HW) where K = in_features//2
    # First half: X[m, k, hw], second half: X[m, k + K, hw]
    # We process BLOCK_M x BLOCK_K x BLOCK_HW tiles

    x_ptrs_first = X_ptr + (offs_m[:, None, None] * 2 * K + offs_k[None, :, None]) * HW + offs_hw[None, None, :]
    x_ptrs_second = X_ptr + (offs_m[:, None, None] * 2 * K + (offs_k[None, :, None] + K)) * HW + offs_hw[None, None, :]

    mask_m = offs_m < M
    mask_k = offs_k < K
    mask_hw = offs_hw < HW
    mask3d = mask_m[:, None, None] & mask_k[None, :, None] & mask_hw[None, None, :]

    x_first = tl.load(x_ptrs_first, mask=mask3d, other=0.0)
    x_second = tl.load(x_ptrs_second, mask=mask3d, other=0.0)

    # GLU: first * sigmoid(second)
    sigmoid_second = tl.sigmoid(x_second)
    glu_out = x_first * sigmoid_second

    # abs
    glu_out = tl.abs(glu_out)

    # bias shape: (K, 1, 1) -> bias[k]
    bias_ptrs = BIAS_ptr + offs_k
    bias_mask = offs_k < K
    bias_val = tl.load(bias_ptrs, mask=bias_mask, other=0.0)  # (BLOCK_K,)

    # add bias: broadcast over M and HW
    out = glu_out + bias_val[None, :, None]

    # OUT shape: (M, K, HW)
    out_ptrs = OUT_ptr + (offs_m[:, None, None] * K + offs_k[None, :, None]) * HW + offs_hw[None, None, :]
    tl.store(out_ptrs, out, mask=mask3d)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.K = in_features // 2
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, C, H, W = x.shape
        K = self.K
        HW = H * W
        x_2d = x.contiguous()

        out = torch.empty((M, K, H, W), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_K = 16
        BLOCK_HW = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K), triton.cdiv(HW, BLOCK_HW))
        _glu_abs_bias_kernel[grid](
            x_2d, self.bias, out,
            M, K, HW,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_HW=BLOCK_HW,
        )
        return out
