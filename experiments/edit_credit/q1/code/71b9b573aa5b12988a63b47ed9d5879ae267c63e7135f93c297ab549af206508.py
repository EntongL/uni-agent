import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_kernel(X, BIAS, OUT,
                         M, N_HALF, H, W,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # x1 is first half: x[m, n, h, w]
    # x2 is second half: x[m, n + N_HALF, h, w]
    x1_ptrs = X + offs_m[:, None, None, None] * (2 * N_HALF * H * W) \
               + offs_n[None, :, None, None] * (H * W) \
               + offs_h[None, None, :, None] * W \
               + offs_w[None, None, None, :]
    x2_ptrs = x1_ptrs + N_HALF * H * W

    mask_m = (offs_m < M)[:, None, None, None]
    mask_n = (offs_n < N_HALF)[None, :, None, None]
    mask_h = (offs_h < H)[None, None, :, None]
    mask_w = (offs_w < W)[None, None, None, :]
    mask = mask_m & mask_n & mask_h & mask_w

    x1 = tl.load(x1_ptrs, mask=mask)
    x2 = tl.load(x2_ptrs, mask=mask)

    # GLU: x1 * sigmoid(x2)
    glu_out = x1 * tl.sigmoid(x2)

    # abs
    glu_out = tl.abs(glu_out)

    # bias: shape (N_HALF, 1, 1), broadcast over M, H, W
    bias_ptrs = BIAS + offs_n[None, :, None, None]
    bias_mask_n = (offs_n < N_HALF)[None, :, None, None]
    bias = tl.load(bias_ptrs, mask=bias_mask_n)

    result = glu_out + bias

    out_ptrs = OUT + offs_m[:, None, None, None] * (N_HALF * H * W) \
                + offs_n[None, :, None, None] * (H * W) \
                + offs_h[None, None, :, None] * W \
                + offs_w[None, None, None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.n_half = in_features // 2
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, N, H, W = x.shape
        N_HALF = self.n_half
        x_contig = x.contiguous()
        out = torch.empty((M, N_HALF, H, W), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_H = 8
        BLOCK_W = 8

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N_HALF, BLOCK_N),
                triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _glu_abs_bias_kernel[grid](x_contig, self.bias, out,
                                   M, N_HALF, H, W,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                   BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
