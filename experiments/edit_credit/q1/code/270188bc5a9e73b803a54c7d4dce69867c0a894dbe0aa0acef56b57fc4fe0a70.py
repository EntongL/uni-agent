import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_silu_where_kernel(
    x_ptr, cond_ptr, out_ptr,
    B, C, H, W,
    x_sb, x_sc, x_sh, x_sw,
    c_sb, c_sh, c_sw,
    BLOCK_M: tl.constexpr,
):
    # Flatten x into (B*C, H*W) conceptually, but we need cond broadcast.
    # Instead, treat as 1D over total elements of x.
    # Each element x[b,c,h,w] needs cond[b,0,h,w].
    # Linear index in x: i = ((b*C + c)*H + h)*W + w
    # From i: w = i % W, h = (i // W) % H, c = (i // (W*H)) % C, b = i // (C*H*W)
    # cond linear index (in cond tensor of shape B,1,H,W): j = b*(H*W) + h*W + w

    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    total = B * C * H * W
    mask = offs < total

    HW = H * W
    CHW = C * H * W

    w = offs % W
    h = (offs // W) % H
    c = (offs // HW) % C
    b = offs // CHW

    # x offset
    x_off = b * x_sb + c * x_sc + h * x_sh + w * x_sw
    x_val = tl.load(x_ptr + x_off, mask=mask, other=0.0)

    # SiLU
    silu_val = x_val * tl.sigmoid(x_val)

    # cond offset: cond shape (B, 1, H, W), strides c_sb (for b), c_sh (for h), c_sw (for w)
    # cond[b, 0, h, w] offset = b*c_sb + h*c_sh + w*c_sw
    cond_off = b * c_sb + h * c_sh + w * c_sw
    cond_val = tl.load(cond_ptr + cond_off, mask=mask, other=0.0)
    sig_cond = tl.sigmoid(cond_val)

    result = tl.where(sig_cond > 0.5, silu_val, 0.0)
    tl.store(out_ptr + x_off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_channels, in_channels, out_channels, kernel_size):
        super().__init__()

    def forward(self, x, condition):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        total = B * C * H * W

        BLOCK_M = 1024
        grid = (triton.cdiv(total, BLOCK_M),)

        _sigmoid_silu_where_kernel[grid](
            x, condition, out,
            B, C, H, W,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            condition.stride(0), condition.stride(2), condition.stride(3),
            BLOCK_M=BLOCK_M,
        )
        return out
