import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool2d_kernel(
    x_ptr, out_ptr,
    channels, height, width,
    BLOCK_W: tl.constexpr,
):
    # 2D grid: axis0 -> (batch, channel, out_row), axis1 -> out_col tile
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    out_h = height // 2
    out_w = width // 2

    b = pid0 // (channels * out_h)
    rem = pid0 % (channels * out_h)
    c = rem // out_h
    oh = rem % out_h

    in_row0 = 2 * oh
    in_row1 = 2 * oh + 1

    col_off = pid1 * BLOCK_W
    w_off = tl.arange(0, BLOCK_W)

    base = x_ptr + (b * channels + c) * height * width
    in_col = 2 * col_off + w_off
    # load the two input rows for this output row
    row0 = tl.load(base + in_row0 * width + in_col)
    row1 = tl.load(base + in_row1 * width + in_col)
    # hardtanh: clamp to [-1, 1]
    row0 = tl.minimum(tl.maximum(row0, -1.0), 1.0)
    row1 = tl.minimum(tl.maximum(row1, -1.0), 1.0)
    # max over the 2x2 block: max of the two rows elementwise
    result = tl.maximum(row0, row1)

    out_base = out_ptr + (b * channels + c) * out_h * out_w
    out_col = col_off + w_off
    tl.store(out_base + oh * out_w + out_col, result)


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
        grid = (batch * channels * out_h, out_w // BLOCK_W)
        _hardtanh_maxpool2d_kernel[grid](
            x, out, channels, height, width,
            BLOCK_W=BLOCK_W,
        )
        return out
