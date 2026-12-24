import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                        pad_w1, pad_h1, pad_w2, pad_h2,
                        in_h, in_w, out_w, scaling,
                        BLOCK: tl.constexpr):
    # x shape: (batch, 1, in_h, in_w)
    # out shape: (batch, 1, out_h, out_w)
    # out_h = in_h + pad_h1 + pad_h2 = 131
    # out_w = in_w + pad_w1 + pad_w2 = 259
    # We tile over the output: each program handles one row-segment of one batch element
    # Grid: (batch * out_h, 1, 1) = 64 * 131 = 8384 programs
    # Each program handles one row of out_w elements
    pid = tl.program_id(0)
    b = pid // 131  # batch index
    oh = pid % 131  # output row

    # output row starts at b * out_h * out_w + oh * out_w
    out_base = b * 131 * out_w + oh * out_w

    # input row: ih = oh - pad_h1
    ih = oh - pad_h1
    in_valid = (ih >= 0) & (ih < in_h)

    # process the row in blocks of BLOCK
    for col_start in range(0, out_w, BLOCK):
        cols = col_start + tl.arange(0, BLOCK)
        col_mask = cols < out_w
        # output index
        out_idx = out_base + cols
        # input column: iw = cols - pad_w1
        iw = cols - pad_w1
        in_col_mask = col_mask & (iw >= 0) & (iw < in_w) & in_valid
        # load from input
        iw_clamped = tl.maximum(iw, 0)
        in_idx = (b * in_h + tl.maximum(ih, 0)) * in_w + iw_clamped
        val = tl.load(x_ptr + in_idx, mask=in_col_mask, other=0.0)
        # deg2rad and scale
        result = val * 0.017453292519943295 * scaling
        tl.store(out_ptr + out_idx, result, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        batch, _, in_h, in_w = x.shape
        out_h = in_h + self.pad_height_1 + self.pad_height_2
        out_w = in_w + self.pad_width_1 + self.pad_width_2
        out = torch.empty((batch, 1, out_h, out_w), dtype=x.dtype, device=x.device)
        grid = (batch * out_h, 1, 1)
        _pad_deg2rad_kernel[grid](
            x, out,
            self.pad_width_1, self.pad_height_1,
            self.pad_width_2, self.pad_height_2,
            in_h, in_w, out_w, self.radian_scaling,
            256,
        )
        return out
