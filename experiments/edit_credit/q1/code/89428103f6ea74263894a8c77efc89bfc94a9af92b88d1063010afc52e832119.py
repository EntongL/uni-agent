import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_tril_kernel(x_ptr, out_ptr,
                      batch_size, in_features, height, width,
                      BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    batch = tl.program_id(0)
    feat = tl.program_id(1)
    block_row_start = tl.program_id(2)
    block_col_start = tl.program_id(3)

    base = x_ptr + (batch * in_features + feat) * height * width
    row_offsets = block_row_start * BLOCK_H + tl.arange(0, BLOCK_H)
    col_offsets = block_col_start * BLOCK_W + tl.arange(0, BLOCK_W)

    rows_ok = row_offsets < height
    cols_ok = col_offsets < width

    offsets = base + row_offsets[:, None] * width + col_offsets[None, :]
    mask = rows_ok[:, None] & cols_ok[None, :]
    x = tl.load(offsets, mask=mask)
    y = x * tl.sigmoid(x)
    # tril keeps elements where col >= row
    tril_mask = col_offsets[None, :] >= row_offsets[:, None]
    y = tl.where(tril_mask & mask, y, 0)
    tl.store(offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        batch_size, in_features, height, width = x.shape
        out = torch.empty_like(x)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (batch_size, in_features,
                triton.cdiv(height, BLOCK_H), triton.cdiv(width, BLOCK_W))
        _silu_tril_kernel[grid](x, out,
                                batch_size, in_features, height, width,
                                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
