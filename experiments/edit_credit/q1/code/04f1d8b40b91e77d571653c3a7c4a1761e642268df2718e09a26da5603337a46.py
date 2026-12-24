import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _triu_adaptive_avg_pool2d_kernel(
    X_ptr, Y_ptr,
    B, C, H, W, OH, OW,
    POOL_H, POOL_W,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    oh_base = pid_oh * BLOCK_OH
    ow_base = pid_ow * BLOCK_OW

    oh_idx = oh_base + tl.arange(0, BLOCK_OH)  # (BLOCK_OH,)
    ow_idx = ow_base + tl.arange(0, BLOCK_OW)  # (BLOCK_OW,)

    oh_valid = oh_idx < OH
    ow_valid = ow_idx < OW

    # Base offset for this (b, c) slice
    base_offset = (pid_b * C + pid_c).to(tl.int64) * H * W

    acc = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=tl.float32)

    for ph in tl.range(0, POOL_H):
        for pw in tl.range(0, POOL_W):
            # Input row/col for each output element in this tile
            in_h = oh_idx * POOL_H + ph  # (BLOCK_OH,)
            in_w = ow_idx * POOL_W + pw  # (BLOCK_OW,)

            # 2D pointer tensor: (BLOCK_OH, BLOCK_OW)
            row_ptrs = in_h.to(tl.int64)[:, None] * W  # (BLOCK_OH, 1)
            col_ptrs = in_w.to(tl.int64)[None, :]      # (1, BLOCK_OW)
            offsets = base_offset + row_ptrs + col_ptrs  # (BLOCK_OH, BLOCK_OW)

            # triu mask: in_h <= in_w (upper triangle including diagonal)
            triu_mask = (in_h[:, None] <= in_w[None, :])  # (BLOCK_OH, BLOCK_OW)

            # boundary mask
            bound_mask = (oh_valid[:, None] & ow_valid[None, :]) & triu_mask

            vals = tl.load(X_ptr + offsets, mask=bound_mask, other=0.0)
            acc += vals.to(tl.float32)

    # Divide by pool area
    pool_area = tl.cast(POOL_H * POOL_W, tl.float32)
    acc = acc / pool_area

    # Store output
    out_base = (pid_b * C + pid_c).to(tl.int64) * OH * OW
    out_row = oh_idx.to(tl.int64)[:, None] * OW
    out_col = ow_idx.to(tl.int64)[None, :]
    out_offsets = out_base + out_row + out_col
    out_mask = oh_valid[:, None] & ow_valid[None, :]

    tl.store(Y_ptr + out_offsets, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels

    def forward(self, x):
        B, C, H, W = x.shape
        OH = self.output_channels
        OW = self.output_channels

        # Pool factors (assuming divisible)
        POOL_H = H // OH
        POOL_W = W // OW

        y = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_OH = 8
        BLOCK_OW = 8

        grid = (B, C, triton.cdiv(OH, BLOCK_OH), triton.cdiv(OW, BLOCK_OW))
        _triu_adaptive_avg_pool2d_kernel[grid](
            x, y,
            B, C, H, W, OH, OW,
            POOL_H, POOL_W,
            BLOCK_OH=BLOCK_OH,
            BLOCK_OW=BLOCK_OW,
        )
        return y
