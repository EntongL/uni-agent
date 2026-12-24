import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    channels, width, pad,
    total_rows,
    BLOCK_W: tl.constexpr,
):
    out_len = width + 2 * pad
    row = tl.program_id(0)
    num_progs = tl.num_programs(0)
    while row < total_rows:
        in_row = x_ptr + row * width
        out_row = out_ptr + row * out_len
        offs = tl.arange(0, BLOCK_W)
        mask = offs < out_len
        src = tl.minimum(tl.maximum(offs - pad, 0), width - 1)
        vals = tl.load(in_row + src, mask=mask, other=0)
        tl.store(out_row + offs, vals, mask=mask)
        row += num_progs


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        pad = self.padding_size
        out_len = width + 2 * pad
        out = torch.empty((batch, channels, out_len), device=x.device, dtype=x.dtype)
        total_rows = batch * channels
        BLOCK_W = max(triton.next_power_of_2(out_len), 16)
        grid = (256,)
        _replication_pad1d_kernel[grid](
            x, out, channels, width, pad, total_rows,
            BLOCK_W=BLOCK_W,
        )
        return out
