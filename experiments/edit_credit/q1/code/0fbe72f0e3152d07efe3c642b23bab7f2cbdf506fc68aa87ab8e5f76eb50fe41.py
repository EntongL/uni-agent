import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_kernel(
    X, Y,
    B, C, H, W, Hs, Ws, S,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    off_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    off_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    src_h = (off_h * S) // Hs
    src_w = (off_w * S) // Ws

    x_base = X + (pid_b * C + pid_c) * (H * W)
    base = x_base + src_h[:, None] * W + src_w[None, :]

    x = tl.load(base)

    y_off = pid_b * (C * Hs * Ws) + pid_c * (Hs * Ws) + off_h[:, None] * Ws + off_w[None, :]
    tl.store(Y + y_off, -x)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        S = self.scale_factor
        Hs = H * S
        Ws = W * S

        out = torch.empty((B, C, Hs, Ws), device=x.device, dtype=x.dtype)

        x2d = x.contiguous()
        y2d = out.contiguous()

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (
            B,
            C,
            triton.cdiv(Hs, BLOCK_H),
            triton.cdiv(Ws, BLOCK_W),
        )
        _upsample_neg_kernel[grid](
            x2d, y2d,
            B, C, H, W, Hs, Ws, S,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
