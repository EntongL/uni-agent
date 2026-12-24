import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    input_ptr, output_ptr,
    in_height, in_width, channels,
    pad_left, pad_top,
    min_val, max_val, padding_value,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles one batch element
    batch = tl.program_id(0)
    out_height = in_height + 2
    out_width = in_width + 2

    for c in range(channels):
        base_in = input_ptr + (batch * channels + c) * in_height * in_width
        base_out = output_ptr + (batch * channels + c) * out_height * out_width

        for oh0 in range(0, out_height, BLOCK_H):
            for ow0 in range(0, out_width, BLOCK_W):
                oh = oh0 + tl.arange(0, BLOCK_H)
                ow = ow0 + tl.arange(0, BLOCK_W)
                ih = oh - pad_top
                iw = ow - pad_left
                valid = (ih >= 0) & (ih < in_height) & (iw >= 0) & (iw < in_width)
                vals = tl.load(base_in + ih * in_width + iw, mask=valid, other=0.0)
                vals = tl.minimum(tl.maximum(vals, min_val), max_val)
                vals = tl.where(valid, vals, padding_value)
                out_mask = (oh < out_height) & (ow < out_width)
                tl.store(base_out + oh * out_width + ow, vals, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        batch, channels, height, width = x.shape
        pad_left, pad_right, pad_top, pad_bot = self.pad_size
        out_height = height + pad_top + pad_bot
        out_width = width + pad_left + pad_right
        out = torch.empty((batch, channels, out_height, out_width), device=x.device, dtype=x.dtype)
        BLOCK_H = 64
        BLOCK_W = 64
        grid = (batch,)
        _clamp_pad2d_kernel[grid](
            x, out, height, width, channels, pad_left, pad_top,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
