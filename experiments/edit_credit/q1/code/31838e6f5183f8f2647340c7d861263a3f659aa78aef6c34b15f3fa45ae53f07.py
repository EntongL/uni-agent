import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_min_kernel(
    x_ptr, out_ptr,
    batch, width, height,
    pad_left, pad_right,
    pad_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # total output width
    out_width = width + pad_left + pad_right
    # each program handles one (batch, height) row across the padded width
    b = pid // height
    h = pid % height
    if b >= batch:
        return
    # output columns for this row
    cols = tl.arange(0, BLOCK)
    mask = cols < out_width
    # map output col -> input col
    in_col = cols - pad_left
    in_mask = mask & (in_col >= 0) & (in_col < width)
    # input layout: (batch, width, height)
    in_idx = (b * width + in_col) * height + h
    vals = tl.load(x_ptr + in_idx, mask=in_mask, other=pad_value)
    res = tl.minimum(vals, 0.0)
    out_idx = (b * out_width + cols) * height + h
    tl.store(out_ptr + out_idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, pad_value, width):
        super().__init__()
        self.pad_left = padding_size[0]
        self.pad_right = padding_size[1]
        self.pad_value = pad_value
        self.width = width

    def forward(self, x):
        x = x.contiguous()
        batch, width, height = x.shape
        out_width = width + self.pad_left + self.pad_right
        out = torch.empty((batch, out_width, height), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(out_width)
        grid = (batch * height,)
        _pad_min_kernel[grid](
            x, out,
            batch, width, height,
            self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK=BLOCK,
        )
        return out
