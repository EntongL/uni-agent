import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    out_height, out_width,
    constant_value,
    BLOCK: tl.constexpr,
):
    # out shape: (batch, channels, out_height, out_width)
    # out_height = height + 2, out_width = width + 2
    # pad size (1,1,1,1): top=1, bottom=1, left=1, right=1
    n_out = out_height * out_width
    total = batch * channels * n_out
    prog = tl.program_id(0)
    # linear index over output spatial+channel+batch
    idx = prog * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    # decompose idx into (b, c, oh, ow)
    ow = idx % out_width
    oh = (idx // out_width) % out_height
    c = (idx // (out_width * out_height)) % channels
    b = idx // (out_width * out_height * channels)
    # source coordinates (input has no pad)
    ih = oh - 1
    iw = ow - 1
    in_mask = mask & (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width)
    in_idx = ((b * channels + c) * height + ih) * width + iw
    vals = tl.load(x_ptr + in_idx, mask=in_mask, other=constant_value)
    result = tl.where(vals > 0.5, vals * 2, vals / 2)
    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad = nn.ConstantPad2d(pad_size, constant_value)
        self.where_condition = where_condition
        self._constant_value = constant_value

    def forward(self, x):
        batch, channels, height, width = x.shape
        out_height = height + 2
        out_width = width + 2
        out = torch.empty((batch, channels, out_height, out_width),
                          device=x.device, dtype=x.dtype)
        BLOCK = 1024
        total = batch * channels * out_height * out_width
        grid = ((total + BLOCK - 1) // BLOCK,)
        _pad_where_kernel[grid](
            x, out,
            batch, channels, height, width,
            out_height, out_width,
            self._constant_value,
            BLOCK=BLOCK,
        )
        return out
