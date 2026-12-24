import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(X, Out,
                      M, C, HW,
                      BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    # X shape: (M, 2*C, HW) where HW = height*width
    # For each output element at (m, c, hw):
    #   x1 = log1p(X[m, c, hw])
    #   x2 = log1p(X[m, c + C, hw])
    #   out = x1 * sigmoid(x2)

    # Build 3D offsets: (BLOCK_M, BLOCK_C, BLOCK_HW)
    # X strides: (2*C*HW, HW, 1)
    x1_ptrs = X + offs_m[:, None, None] * (2 * C * HW) + offs_c[None, :, None] * HW + offs_hw[None, None, :]
    x2_ptrs = X + offs_m[:, None, None] * (2 * C * HW) + (offs_c[None, :, None] + C) * HW + offs_hw[None, None, :]

    mask_m = offs_m[:, None, None] < M
    mask_c = offs_c[None, :, None] < C
    mask_hw = offs_hw[None, None, :] < HW
    mask = mask_m & mask_c & mask_hw

    x1 = tl.load(x1_ptrs, mask=mask, other=0.0)
    x2 = tl.load(x2_ptrs, mask=mask, other=0.0)

    x1 = tl.log1p(x1)
    x2 = tl.log1p(x2)

    # sigmoid(x2) = 1 / (1 + exp(-x2))
    sig_x2 = 1.0 / (1.0 + tl.exp(-x2))

    result = x1 * sig_x2

    # Out shape: (M, C, HW)
    # Out strides: (C*HW, HW, 1)
    out_ptrs = Out + offs_m[:, None, None] * (C * HW) + offs_c[None, :, None] * HW + offs_hw[None, None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        M, C2, H, W = x.shape
        C = C2 // 2
        HW = H * W
        x_reshaped = x.reshape(M, C2, HW)
        out = torch.empty((M, C, HW), device=x.device, dtype=x.dtype)

        BLOCK_M = 8
        BLOCK_C = 32
        BLOCK_HW = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(C, BLOCK_C), triton.cdiv(HW, BLOCK_HW))
        _log1p_glu_kernel[grid](x_reshaped, out, M, C, HW,
                                BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)

        return out.reshape(M, C, H, W)
