import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, out_ptr,
    batch, in_channels, height, width,
    pad_left, pad_right, pad_top, pad_bottom,
    rounding_divisor,
    BLOCK: tl.constexpr,
):
    # Output spatial dims
    out_h = height + pad_top + pad_bottom
    out_w = width + pad_left + pad_right
    # Total output elements
    plane_size = out_h * out_w
    total = batch * in_channels * plane_size

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Each program handles a contiguous chunk of the flattened output
    chunk = total // num_progs
    start = pid * chunk
    if pid == num_progs - 1:
        end = total
    else:
        end = start + chunk

    for offset in range(start, end, BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < end

        # Decompose flat index into (b, c, oh, ow)
        # Layout: [batch, in_channels, out_h, out_w]
        ow = idx % out_w
        tmp = idx // out_w
        oh = tmp % out_h
        bc = tmp // out_h
        c = bc % in_channels
        b = bc // in_channels

        # Source coordinates
        sh = oh - pad_top
        sw = ow - pad_left

        # Valid source mask
        valid = (sh >= 0) & (sh < height) & (sw >= 0) & (sw < width) & mask

        # Source flat index: [batch, in_channels, height, width]
        src_idx = ((b * in_channels + c) * height + sh) * width + sw
        src_idx = tl.where(valid, src_idx, 0)

        val = tl.load(x_ptr + src_idx, mask=valid, other=0.0)
        # Round to nearest multiple of rounding_divisor using round-half-to-even
        scaled = val / rounding_divisor
        floor_v = tl.floor(scaled)
        frac = scaled - floor_v
        # For non-half cases: floor(scaled + 0.5) gives correct rounding
        round_half_up = tl.floor(scaled + 0.5)
        # For exact half cases: pick the even integer among floor_v and floor_v+1
        is_half = (frac == 0.5)
        floor_is_even = (tl.abs(floor_v) % 2 == 0)
        even_candidate = tl.where(floor_is_even, floor_v, floor_v + 1)
        rounded = tl.where(is_half, even_candidate, round_half_up)
        val = rounded * rounding_divisor
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        batch, in_channels, height, width = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        out_h = height + pad_top + pad_bottom
        out_w = width + pad_left + pad_right
        out = torch.empty((batch, in_channels, out_h, out_w), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        grid = (256,)

        _pad_round_kernel[grid](
            x, out,
            batch, in_channels, height, width,
            pad_left, pad_right, pad_top, pad_bottom,
            self.rounding_divisor,
            BLOCK=BLOCK,
        )
        return out
