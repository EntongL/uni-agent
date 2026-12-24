import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_kernel(x_ptr, bias_ptr, out_ptr,
                         B, C_half, HW, H, W,
                         BLOCK_M: tl.constexpr,
                         BLOCK_N: tl.constexpr):
    # We flatten (C_half, H, W) into a 2D tile of (C_half, HW)
    # But since C_half and HW are separate dims, let's do:
    # pid(0) -> c_block, pid(1) -> hw_block, and loop over b
    # Actually let's use: pid(0) -> b, pid(1) -> c_block, pid(2) -> hw_block
    # But HW = H*W = 1024, C_half = 64, B = 64
    # Let's tile over (c, hw) 2D with b as outer

    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    offs_c = pid_c * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_hw = pid_hw * BLOCK_M + tl.arange(0, BLOCK_M)

    # Convert hw linear index to (h, w)
    # hw index = h * W + w
    h_idx = offs_hw // W
    w_idx = offs_hw % W

    # x shape: (B, 2*C_half, H, W) contiguous
    # element (b, c, h, w) is at offset: b * (2*C_half*H*W) + c * (H*W) + h * W + w
    # = b * (2*C_half*HW) + c * HW + hw

    base_x = x_ptr + pid_b * (2 * C_half * HW)
    # first half: c in [0, C_half)
    # second half: c + C_half
    x_first_ptrs = base_x + offs_c[None, :] * HW + offs_hw[:, None]
    x_second_ptrs = x_first_ptrs + C_half * HW

    mask_c = offs_c[None, :] < C_half
    mask_hw = offs_hw[:, None] < HW
    mask = mask_c & mask_hw

    x_first = tl.load(x_first_ptrs, mask=mask, other=0.0)
    x_second = tl.load(x_second_ptrs, mask=mask, other=0.0)

    glu_out = x_first * tl.sigmoid(x_second)
    glu_out = tl.abs(glu_out)

    bias_vals = tl.load(bias_ptr + offs_c, mask=offs_c < C_half, other=0.0)
    glu_out = glu_out + bias_vals[None, :]

    # out shape: (B, C_half, H, W) contiguous
    # element (b, c, h, w) at: b * (C_half*HW) + c * HW + hw
    out_ptrs = out_ptr + pid_b * (C_half * HW) + offs_c[None, :] * HW + offs_hw[:, None]
    tl.store(out_ptrs, glu_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.C_half = in_features // 2
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        C_half = self.C_half
        HW = H * W
        x = x.contiguous()
        out = torch.empty((B, C_half, H, W), device=x.device, dtype=x.dtype)

        BLOCK_M = 64  # tiles along HW
        BLOCK_N = 64  # tiles along C_half

        grid = (B,
                triton.cdiv(C_half, BLOCK_N),
                triton.cdiv(HW, BLOCK_M))

        _glu_abs_bias_kernel[grid](
            x, self.bias, out,
            B, C_half, HW, H, W,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
