import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_silu_where_kernel(
    x_ptr, cond_ptr, out_ptr,
    B, C, HW,
    x_stride_b, x_stride_c, x_stride_hw,
    cond_stride_b, cond_stride_hw,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    c_mask = offs_c < C
    hw_mask = offs_hw < HW
    bc_mask = c_mask[:, None] & hw_mask[None, :]  # (BLOCK_C, BLOCK_HW)

    # x is (B, C, HW) flattened: x[b, c, hw] at x_ptr + b*x_stride_b + c*x_stride_c + hw*x_stride_hw
    # For fixed b=pid_b:
    x_offsets = (
        pid_b * x_stride_b +
        offs_c[:, None] * x_stride_c +
        offs_hw[None, :] * x_stride_hw
    )  # (BLOCK_C, BLOCK_HW)

    x_vals = tl.load(x_ptr + x_offsets, mask=bc_mask, other=0.0)

    # SiLU: x * sigmoid(x)
    silu_x = x_vals * tl.sigmoid(x_vals)

    # condition is (B, HW) flattened: cond[b, hw] at cond_ptr + b*cond_stride_b + hw*cond_stride_hw
    cond_offsets = pid_b * cond_stride_b + offs_hw * cond_stride_hw  # (BLOCK_HW,)
    cond_vals = tl.load(cond_ptr + cond_offsets, mask=hw_mask, other=0.0)  # (BLOCK_HW,)
    sig_cond = tl.sigmoid(cond_vals)  # (BLOCK_HW,)

    # Broadcast: (BLOCK_HW,) -> (1, BLOCK_HW) -> (BLOCK_C, BLOCK_HW)
    mask_gt = (sig_cond[None, :] > 0.5)  # (1, BLOCK_HW) broadcasts to (BLOCK_C, BLOCK_HW)

    result = tl.where(mask_gt, silu_x, tl.zeros_like(silu_x))

    out_offsets = x_offsets  # same layout as x
    tl.store(out_ptr + out_offsets, result, mask=bc_mask)


class ModelNew(nn.Module):
    def __init__(self, condition_channels, in_channels, out_channels, kernel_size):
        super().__init__()

    def forward(self, x, condition):
        B, C, H, W = x.shape
        HW = H * W
        # x is contiguous (B, C, H, W) -> flatten to (B, C, HW)
        # condition is (B, 1, H, W) -> flatten to (B, HW)
        x_2d = x.view(B, C, HW)
        cond_2d = condition.view(B, HW)

        out = torch.empty_like(x)
        out_2d = out.view(B, C, HW)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = 64

        grid = (B, triton.cdiv(C, BLOCK_C), triton.cdiv(HW, BLOCK_HW))

        _sigmoid_silu_where_kernel[grid](
            x_2d, cond_2d, out_2d,
            B, C, HW,
            x_2d.stride(0), x_2d.stride(1), x_2d.stride(2),
            cond_2d.stride(0), cond_2d.stride(1),
            BLOCK_C=BLOCK_C,
            BLOCK_HW=BLOCK_HW,
        )
        return out
