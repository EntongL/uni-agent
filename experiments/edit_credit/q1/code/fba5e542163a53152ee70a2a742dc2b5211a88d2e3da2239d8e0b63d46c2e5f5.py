import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_gather_kernel(
    x_ptr, index_ptr, out_ptr,
    C, H, W,
    pad_left, pad_right, pad_top, pad_bottom,
    pad_value,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, out_h, out_w) pixel.
    b = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)

    # Gather channel index for this pixel
    idx = tl.load(index_ptr + (b * (H + pad_top + pad_bottom) + oh) * (W + pad_left + pad_right) + ow)

    # Map output coords back to input coords
    ih = oh - pad_top
    iw = ow - pad_left

    # In-bounds check for the padded region
    in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & (idx < C)

    # Load the value from x if in bounds, else pad_value
    val = tl.where(in_bounds,
                   tl.load(x_ptr + (b * C + idx) * H * W + ih * W + iw),
                   tl.full([1], pad_value, dtype=x_ptr.dtype.element_ty))

    tl.store(out_ptr + (b * C + idx) * (H + pad_top + pad_bottom) * (W + pad_left + pad_right) + oh * (W + pad_left + pad_right) + ow, val)


class ModelNew(nn.Module):
    def __init__(self, input_channels, pad_value, padding):
        super().__init__()
        self.input_channels = input_channels
        self.pad_value = pad_value
        self.padding = padding  # (left, right, top, bottom)

    def forward(self, x, index):
        B, C, H, W = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.padding
        out_h = H + pad_top + pad_bottom
        out_w = W + pad_left + pad_right

        out = torch.empty((B, C, out_h, out_w), dtype=x.dtype, device=x.device)

        grid = (B, out_h, out_w)
        _pad_gather_kernel[grid](
            x, index, out,
            C, H, W,
            pad_left, pad_right, pad_top, pad_bottom,
            self.pad_value,
            BLOCK=1,
        )
        return out
