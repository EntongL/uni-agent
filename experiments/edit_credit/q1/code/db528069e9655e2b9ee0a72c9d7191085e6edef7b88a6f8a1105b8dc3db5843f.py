import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pad_kernel(
    x_ptr, out_ptr,
    total,
    pad_left, pad_right,
    value,
    length,
    BLOCK: tl.constexpr,
):
    # total = batch * channels * out_length
    # out_length = length + pad_left + pad_right
    for start in range(0, total, BLOCK * tl.num_programs(0)):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        # decompose into (b*c, col)
        col = offs % out_length
        is_pad_left = col < pad_left
        is_pad_right = col >= (length + pad_left)
        is_valid = ~is_pad_left & ~is_pad_right
        src_col = tl.where(is_valid, col - pad_left, 0)
        # row index (b*c) is offs // out_length; src offset within input
        src_off = (offs // out_length) * length + src_col
        x = tl.load(x_ptr + src_off, mask=mask & is_valid, other=1.0)
        y = tl.math.rsqrt(x)
        y = tl.where(is_pad_left, value, y)
        y = tl.where(is_pad_right, value, y)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding, value):
        super().__init__()
        self.padding = padding
        self.value = value

    def forward(self, x):
        pad_left, pad_right = self.padding
        length = x.shape[-1]
        out_length = length + pad_left + pad_right
        out = torch.empty(x.shape[:-1] + (out_length,), dtype=x.dtype, device=x.device)
        total = out.numel()
        BLOCK = 1024
        grid = (256,)
        _rsqrt_pad_kernel[grid](
            x, out, total,
            pad_left, pad_right,
            self.value,
            length,
            BLOCK=BLOCK,
        )
        return out
