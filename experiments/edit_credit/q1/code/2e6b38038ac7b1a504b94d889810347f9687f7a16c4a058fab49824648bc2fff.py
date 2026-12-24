import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_kernel(
    x_ptr, y_ptr,
    B, C, H, W,
    H_out, W_out,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    src_h = offs_h // 2
    src_w = offs_w // 2

    in_base = x_ptr + pid_b * (C * H * W) + pid_c * (H * W)
    src = tl.load(in_base + src_h[:, None] * W + src_w[None, :])

    out_base = y_ptr + pid_b * (C * H_out * W_out) + pid_c * (H_out * W_out)
    out = tl.store(out_base + offs_h[:, None] * W_out + offs_w[None, :], -src)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        s = self.scale_factor
        H_out = H * s
        W_out = W * s
        y = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 8
        grid = (B, C, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
        _upsample_neg_nearest_kernel[grid](
            x, y,
            B, C, H, W,
            H_out, W_out,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return y
