import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_flip_kernel(
    x_ptr, out_ptr,
    B, C, H, W,  # input spatial dims
    OH, OW,      # output spatial dims (= H+4, W+4)
    pad_val,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    h = h0 + tl.arange(0, BLOCK_H)
    w = w0 + tl.arange(0, BLOCK_W)

    # out[b,c,h,w] = x[B-1-b, C-1-c, OH-1-h-2, OW-1-w-2]
    in_h = (OH - 1) - h - 2
    in_w = (OW - 1) - w - 2

    mask_h = (h < OH)
    mask_w = (w < OW)

    src_valid = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)
    src_valid2d = (src_valid[:, None] & mask_h[:, None]) & (mask_w[None, :])

    b_in = B - 1 - pid_b
    c_in = C - 1 - pid_c

    xh = in_h.to(tl.int32)
    xw = in_w.to(tl.int32)

    offs = b_in * (C * H * W) + c_in * (H * W) + xh[:, None] * W + xw[None, :]
    vals = tl.load(x_ptr + offs, mask=src_valid2d, other=0.0)

    out_vals = tl.where(src_valid2d, vals, pad_val)

    ooffs = pid_b * (C * OH * OW) + pid_c * (OH * OW) + h[:, None] * OW + w[None, :]
    tl.store(out_ptr + ooffs, out_vals, mask=mask_h[:, None] & mask_w[None, :])


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        pad = 2
        OH = H + 2 * pad
        OW = W + 2 * pad

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (B, C, triton.cdiv(OH, BLOCK_H), triton.cdiv(OW, BLOCK_W))
        _pad_flip_kernel[grid](
            x, out,
            B, C, H, W,
            OH, OW,
            self.padding_value,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
