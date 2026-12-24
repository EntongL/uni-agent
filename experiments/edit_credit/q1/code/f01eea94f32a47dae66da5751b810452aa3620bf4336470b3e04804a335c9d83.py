import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_min_kernel(
    x_ptr, out_ptr,
    batch, width, height,
    pad_left, pad_right,
    out_height,
    pad_value,
    BLOCK: tl.constexpr,
):
    # input layout: (batch, width, height); pad applied on last dim (height)
    # output layout: (batch, width, out_height) flattened
    pid = tl.program_id(0)
    # each program handles one (batch, width) row across out_height
    bw = pid
    if bw >= batch * width:
        return
    b = bw // width
    w = bw % width
    cols = tl.arange(0, BLOCK)
    mask = cols < out_height
    in_col = cols - pad_left
    in_mask = mask & (in_col >= 0) & (in_col < height)
    in_idx = (b * width + w) * height + in_col
    vals = tl.load(x_ptr + in_idx, mask=in_mask, other=pad_value)
    res = tl.minimum(vals, 0.0)
    out_idx = (b * width + w) * out_height + cols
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
        out_height = height + self.pad_left + self.pad_right
        out = torch.empty((batch * width * out_height,), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(out_height)
        grid = (batch * width,)
        _pad_min_kernel[grid](
            x, out,
            batch, width, height,
            self.pad_left, self.pad_right,
            out_height,
            self.pad_value,
            BLOCK=BLOCK,
        )
        return out
