import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    input_ptr, output_ptr,
    in_height, in_width, batch, channels,
    pad_left, pad_top,
    min_val, max_val, padding_value,
    BLOCK_SIZE: tl.constexpr,
):
    # Total output elements
    out_height = in_height + 2
    out_width = in_width + 2
    total_out = batch * channels * out_height * out_width

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offset = pid * BLOCK_SIZE

    for i in range(offset, total_out, num_progs * BLOCK_SIZE):
        idx = i + tl.arange(0, BLOCK_SIZE)
        # Compute output coordinates
        ow = idx % out_width
        temp = idx // out_width
        oh = temp % out_height
        bc = temp // out_height
        c = bc % channels
        b = bc // channels

        ih = oh - pad_top
        iw = ow - pad_left
        valid = (ih >= 0) & (ih < in_height) & (iw >= 0) & (iw < in_width)

        in_idx = (b * channels + c) * in_height * in_width + ih * in_width + iw
        vals = tl.load(input_ptr + in_idx, mask=valid & (idx < total_out), other=0.0)
        vals = tl.minimum(tl.maximum(vals, min_val), max_val)
        vals = tl.where(valid, vals, padding_value)
        tl.store(output_ptr + idx, vals, mask=idx < total_out)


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
        total_out = batch * channels * out_height * out_width
        BLOCK_SIZE = 4096
        num_progs = 256
        _clamp_pad2d_kernel[(num_progs,)](
            x, out, height, width, batch, channels, pad_left, pad_top,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
