import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_isin_kernel(
    x_ptr, elements_ptr, out_ptr, mask_ptr,
    num_elements,
    batch, channels, height, width,
    pad_left, pad_top, pad_right, pad_bottom,
    BLOCK: tl.constexpr,
):
    # each program handles one (batch, channel) plane
    plane_id = tl.program_id(0)
    b = plane_id // channels
    c = plane_id % channels

    # output plane size
    out_h = height + pad_top + pad_bottom
    out_w = width + pad_left + pad_right

    # iterate over output rows
    for oy in range(0, out_h):
        # source row in x
        sy = oy - pad_top
        in_range_y = (sy >= 0) & (sy < height)
        for ox in range(0, out_w, BLOCK):
            ox_idx = ox + tl.arange(0, BLOCK)
            ox_mask = ox_idx < out_w
            sx = ox_idx - pad_left
            in_range_x = (sx >= 0) & (sx < width)
            valid = in_range_y & in_range_x & ox_mask
            # load from x
            src_idx = (b * channels + c) * height * width + sy * width + sx
            vals = tl.load(x_ptr + src_idx, mask=valid, other=0.0)
            # store padded output
            out_idx = (b * channels + c) * out_h * out_w + oy * out_w + ox_idx
            tl.store(out_ptr + out_idx, vals, mask=ox_mask)
            # compute isin mask for source element using exact equality
            if in_range_y:
                elem_vals = tl.load(elements_ptr + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < num_elements, other=0.0)
                match = tl.max((vals[None, :] == elem_vals[:, None]).to(vals.dtype), axis=0)
                tl.store(mask_ptr + (b * channels + c) * height * width + sy * width + sx, match.to(mask_ptr.dtype.element_ty), mask=in_range_x & ox_mask)


class ModelNew(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x, elements):
        batch, channels, height, width = x.shape
        pad_left, pad_top, pad_right, pad_bottom = self.pad
        out_h = height + pad_top + pad_bottom
        out_w = width + pad_left + pad_right
        out = torch.empty((batch, channels, out_h, out_w), dtype=x.dtype, device=x.device)
        mask = torch.empty((batch, channels, height, width), dtype=torch.bool, device=x.device)
        num_elements = elements.shape[0]
        BLOCK = 64
        _zero_pad_isin_kernel[(batch * channels,)](
            x, elements, out, mask,
            num_elements,
            batch, channels, height, width,
            pad_left, pad_top, pad_right, pad_bottom,
            BLOCK=BLOCK,
        )
        return out, mask
