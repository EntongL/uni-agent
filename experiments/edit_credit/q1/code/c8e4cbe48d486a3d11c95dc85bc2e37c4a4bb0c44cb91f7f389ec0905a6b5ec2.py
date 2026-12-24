import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pad1d_kernel(
    x_ptr,
    out_ptr,
    batch,
    channels,
    length,
    out_length,
    pad_left,
    pad_right,
    value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # total output elements = batch * channels * out_length
    total = batch * channels * out_length
    for off in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose linear index into (b, c, o)
        o = idx % out_length
        bc = idx // out_length
        c = bc % channels
        b = bc // channels
        # input index within [0, length) if in the padded region
        in_o = o - pad_left
        valid = mask & (in_o >= 0) & (in_o < length)
        in_idx = b * channels * length + c * length + in_o
        val = tl.load(x_ptr + in_idx, mask=valid, other=0.0)
        val = tl.rsqrt(val)
        val = tl.where(valid, val, value)
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding, value):
        super().__init__()
        self.pad_left = padding[0]
        self.pad_right = padding[1]
        self.value = float(value)

    def forward(self, x):
        batch, channels, length = x.shape
        out_length = length + self.pad_left + self.pad_right
        out = torch.empty((batch, channels, out_length), device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (256,)
        _rsqrt_pad1d_kernel[grid](
            x,
            out,
            batch,
            channels,
            length,
            out_length,
            self.pad_left,
            self.pad_right,
            self.value,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
