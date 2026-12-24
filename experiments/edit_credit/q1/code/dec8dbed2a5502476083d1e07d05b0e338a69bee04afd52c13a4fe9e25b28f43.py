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
    out_h, out_w,
    total_pixels,
):
    # Each program handles a strided set of output pixels
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for i in range(pid, total_pixels, num_progs):
        # Decompose flat index into (b, oh, ow)
        ow = i % out_w
        tmp = i // out_w
        oh = tmp % out_h
        b = tmp // out_h

        # Gather channel index for this pixel
        idx = tl.load(index_ptr + (b * out_h + oh) * out_w + ow)

        # Map output coords back to input coords
        ih = oh - pad_top
        iw = ow - pad_left

        # In-bounds check for the padded region
        in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & (idx < C)

        # Load the value from x if in bounds, else pad_value
        if in_bounds:
            val = tl.load(x_ptr + (b * C + idx) * H * W + ih * W + iw)
        else:
            val = pad_value

        # Output shape is (B, 1, out_h, out_w), so flat index is (b * out_h + oh) * out_w + ow
        tl.store(out_ptr + (b * out_h + oh) * out_w + ow, val)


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

        # Output shape matches gather result: (B, 1, out_h, out_w)
        out = torch.empty((B, 1, out_h, out_w), dtype=x.dtype, device=x.device)

        total_pixels = B * out_h * out_w
        grid = (256,)
        _pad_gather_kernel[grid](
            x, index, out,
            C, H, W,
            pad_left, pad_right, pad_top, pad_bottom,
            self.pad_value,
            out_h, out_w,
            total_pixels,
            num_warps=4,
        )
        return out
