import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_sigmoid_kernel(X, OUT,
                         B, C, H, W,
                         s1, s2,
                         TILE_ROWS: tl.constexpr,
                         TILE_W: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * TILE_ROWS

    offs_rows = row_start + tl.arange(0, TILE_ROWS)
    offs_w = tl.arange(0, TILE_W)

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
    x_vals = tl.load(x_ptrs)

    # Sigmoid
    y_vals = tl.sigmoid(x_vals)

    # Store output tile
    out_ptrs = OUT + offs_rows[:, None] * W + offs_w[None, :]
    tl.store(out_ptrs, y_vals)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        B, C, H, W = x.shape
        s1, s2 = self.shift_amount
        x = x.contiguous()
        out = torch.empty_like(x)

        TILE_W = triton.next_power_of_2(W)
        TILE_ROWS = 16
        total_rows = B * C * H
        grid = (triton.cdiv(total_rows, TILE_ROWS),)

        _roll_sigmoid_kernel[grid](
            x, out,
            B, C, H, W,
            s1, s2,
            TILE_ROWS=TILE_ROWS,
            TILE_W=TILE_W,
        )
        return out
