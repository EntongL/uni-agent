import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_sigmoid_kernel(X, OUT,
                         B, C, H, W,
                         s1, s2,
                         TOTAL_ROWS,
                         TILE_ROWS: tl.constexpr,
                         TILE_W: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * TILE_ROWS

    offs_rows = row_start + tl.arange(0, TILE_ROWS)
    offs_w = tl.arange(0, TILE_W)

    # Mask for rows (in case TOTAL_ROWS not divisible by TILE_ROWS)
    row_mask = offs_rows < TOTAL_ROWS

    # Decompose flat row index into (b, c, h)
    h = offs_rows % H
    c = (offs_rows // H) % C
    b = offs_rows // (H * C)

    # Compute rolled source indices
    src_c = (c - s1) % C
    src_h = (h - s2) % H

    src_flat_row = b * (C * H) + src_c * H + src_h

    # Load input tile [TILE_ROWS, TILE_W]
    x_ptrs = X + src_flat_row[:, None] * W + offs_w[None, :]
    x_mask = row_mask[:, None] & (offs_w[None, :] < W)
    x_vals = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # Sigmoid: 1 / (1 + exp(-x))
    y_vals = 1.0 / (1.0 + tl.exp(-x_vals))

    # Store output tile
    out_ptrs = OUT + offs_rows[:, None] * W + offs_w[None, :]
    tl.store(out_ptrs, y_vals, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        B, C, H, W = x.shape
        s1, s2 = self.shift_amount
        x = x.contiguous()
        out = torch.empty_like(x)

        TILE_W = 256
        TILE_ROWS = 16
        total_rows = B * C * H
        num_programs = triton.cdiv(total_rows, TILE_ROWS)
        grid = (num_programs,)

        _roll_sigmoid_kernel[grid](
            x, out,
            B, C, H, W,
            s1, s2,
            total_rows,
            TILE_ROWS=TILE_ROWS,
            TILE_W=TILE_W,
        )
        return out
