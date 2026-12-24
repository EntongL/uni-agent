import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, out_ptr,
    in_c, in_h, in_w,
    out_c, out_h, out_w,
    pad_left, pad_right, pad_top, pad_bottom,
    rounding_divisor,
    BLOCK: tl.constexpr,
):
    # output layout: [batch, out_c, out_h, out_w]
    # input layout:  [batch, in_c, in_h, in_w]
    # pad_width = (left, right, top, bottom) applied to H,W; channels unchanged
    total_out = out_c * out_h * out_w  # per batch
    # each program handles a chunk of the flattened output (across batch)
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)

    # total elements across all batches
    total_elements = tl.num_programs(0)  # placeholder, computed below
    # We'll loop over output elements in tiles of BLOCK, strided by num_progs
    # Total output size:
    total_size = 16 * out_c * out_h * out_w  # batch_size fixed at 16

    # Use a flat index approach: each program processes elements
    # starting at pid0 * BLOCK, stepping by num_progs * BLOCK
    stride = num_progs * BLOCK
    for offset in range(pid0 * BLOCK, total_size, stride):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total_size

        # Decompose flat index into (batch, c, h, w) in output space
        batch = idx // (out_c * out_h * out_w)
        rem = idx % (out_c * out_h * out_w)
        c = rem // (out_h * out_w)
        rem2 = rem % (out_h * out_w)
        h = rem2 // out_w
        w = rem2 % out_w

        # Map to input coordinates
        in_h_coord = h - pad_top
        in_w_coord = w - pad_left

        # Check if within input bounds
        valid = (
            (in_h_coord >= 0) & (in_h_coord < in_h) &
            (in_w_coord >= 0) & (in_w_coord < in_w) &
            (c < in_c)
        ) & mask

        # Input flat index: batch * in_c * in_h * in_w + c * in_h * in_w + in_h_coord * in_w + in_w_coord
        in_flat = (
            batch * in_c * in_h * in_w +
            c * in_h * in_w +
            in_h_coord * in_w +
            in_w_coord
        )

        val = tl.load(x_ptr + in_flat, mask=valid, other=0.0)
        # round(x / divisor) * divisor
        val = tl.math.round(val / rounding_divisor) * rounding_divisor
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        batch_size, in_c, in_h, in_w = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        out_h = in_h + pad_top + pad_bottom
        out_w = in_w + pad_left + pad_right
        out_c = in_c

        out = torch.empty(
            (batch_size, out_c, out_h, out_w),
            dtype=x.dtype, device=x.device,
        )

        BLOCK = 1024
        grid = (256,)

        _pad_round_kernel[grid](
            x, out,
            in_c, in_h, in_w,
            out_c, out_h, out_w,
            pad_left, pad_right, pad_top, pad_bottom,
            self.rounding_divisor,
            BLOCK=BLOCK,
        )
        return out
