import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(X, OUT,
                    C, H, W,
                    OH, OW,
                    padding_value,
                    BLOCK_H: tl.constexpr,
                    BLOCK_W: tl.constexpr):
    # Each program handles one (b, c) plane tile region over full padded H,W.
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    # Padded output spatial dims are OH = H+2, OW = W+2.
    # We tile over the padded output spatial grid.
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    # Mask over padded output spatial extent.
    mask_h = offs_h < OH
    mask_w = offs_w < OW
    mask2d = mask_h[:, None] & mask_w[None, :]

    # Source coordinates in original x: h_src = h_out - 1, w_src = w_out - 1.
    h_src = offs_h - 1
    w_src = offs_w - 1

    # Valid interior where 0 <= h_src < H and 0 <= w_src < W.
    interior_h = (h_src >= 0) & (h_src < H)
    interior_w = (w_src >= 0) & (w_src < W)
    interior = (interior_h[:, None] & interior_w[None, :]) & mask2d

    # Source base pointer for this (b, c) plane: X[b, c, :, :]
    # X layout: (B, C, H, W) contiguous.
    x_base = X + (pid_b * C + pid_c) * (H * W)

    # Build 2d source offsets for interior loads.
    src_off = h_src[:, None] * W + w_src[None, :]
    # Clamp to avoid OOB reads for masked lanes.
    safe_h = tl.where(interior_h, h_src, 0)
    safe_w = tl.where(interior_w, w_src, 0)
    safe_off = safe_h[:, None] * W + safe_w[None, :]

    x_vals = tl.load(x_base + safe_off, mask=mask2d, other=0.0)
    e_vals = tl.exp(x_vals)

    # Where interior is valid, use exp; else padding_value.
    result = tl.where(interior, e_vals, padding_value)

    # Output base pointer: OUT[b, c, :, :] with padded spatial dims OH, OW.
    out_base = OUT + (pid_b * C + pid_c) * (OH * OW)
    out_off = offs_h[:, None] * OW + offs_w[None, :]
    tl.store(out_base + out_off, result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = in_channels
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H + 2
        OW = W + 2

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        # Choose block sizes covering padded spatial extent.
        BLOCK_H = triton.next_power_of_2(OH)
        BLOCK_W = triton.next_power_of_2(OW)

        grid = (B, C)
        _exp_pad_kernel[grid](
            x, out,
            C, H, W,
            OH, OW,
            self.padding_value,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
