import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool2d_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # output spatial dims
    out_h = height // 2
    out_w = width // 2
    # each program handles one (batch, channel, out_row) tile of BLOCK_W out cols
    out_cols_per_row = out_w // BLOCK_W
    row_idx = pid // out_cols_per_row
    col_idx = pid % out_cols_per_row

    b = row_idx // (channels * out_h)
    rem = row_idx % (channels * out_h)
    c = rem // out_h
    oh = rem % out_h

    # input row range for this output row: 2*oh, 2*oh+1
    in_row0 = 2 * oh
    in_row1 = 2 * oh + 1

    col_off = col_idx * BLOCK_W
    w_off = tl.arange(0, BLOCK_W)
    h_off = tl.arange(0, 2)

    # load 2x2 blocks: shape [2, BLOCK_W]
    base = x_ptr + (b * channels + c) * height * width
    # rows: in_row0 + h_off (2 rows), cols: 2*col_off + w_off (BLOCK_W cols)
    in_col = 2 * col_off + w_off
    ptrs = base + (in_row0 + h_off)[:, None] * width + in_col[None, :]
    mask_w = in_col[None, :] < width
    vals = tl.load(ptrs, mask=mask_w, other=float('-inf'))
    # hardtanh: clamp to [-1, 1]
    vals = tl.minimum(tl.maximum(vals, -1.0), 1.0)
    # max over the 2 rows (kernel dim)
    result = tl.max(vals, axis=0)  # shape [BLOCK_W]

    out_base = out_ptr + (b * channels + c) * out_h * out_w
    out_col = col_off + w_off
    out_mask = out_col < out_w
    tl.store(out_base + oh * out_w + out_col, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out_h = height // 2
        out_w = width // 2
        out = torch.empty((batch, channels, out_h, out_w), dtype=x.dtype, device=x.device)

        BLOCK_W = 128
        out_cols_per_row = out_w // BLOCK_W
        grid = (batch * channels * out_h * out_cols_per_row,)
        _hardtanh_maxpool2d_kernel[grid](
            x, out, batch, channels, height, width,
            BLOCK_H=2, BLOCK_W=BLOCK_W,
        )
        return out
