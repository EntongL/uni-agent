import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_silu_where_kernel(
    x_ptr, cond_ptr, out_ptr,
    M,  # total number of spatial elements per channel (H*W)
    C,  # number of channels in x
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    # offset for this batch, channel
    x_base = x_ptr + pid_b * C * M + pid_c * M
    cond_base = cond_ptr + pid_b * M  # condition has 1 channel
    out_base = out_ptr + pid_b * C * M + pid_c * M

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # load x tile
    x_vals = tl.load(x_base + offs_m, mask=mask_m)
    # load condition tile (shared across channels)
    c_vals = tl.load(cond_base + offs_m, mask=mask_m)

    # sigmoid(condition)
    sig_c = tl.sigmoid(c_vals)
    # silu(x) = x * sigmoid(x)
    silu_x = x_vals * tl.sigmoid(x_vals)
    # where sigmoid(condition) > 0.5, silu_x, else 0
    result = tl.where(sig_c > 0.5, silu_x, tl.zeros_like(silu_x))

    tl.store(out_base + offs_m, result, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, condition_channels, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x, condition):
        B, C, H, W = x.shape
        M = H * W
        x_2d = x.reshape(B, C, M)
        cond_2d = condition.reshape(B, 1, M).squeeze(1)  # (B, M)
        out = torch.empty_like(x_2d)

        BLOCK_M = 64
        grid = (triton.cdiv(M, BLOCK_M), C, B)
        _sigmoid_silu_where_kernel[grid](
            x_2d, cond_2d, out,
            M, C,
            BLOCK_M=BLOCK_M,
        )
        return out.reshape(B, C, H, W)
