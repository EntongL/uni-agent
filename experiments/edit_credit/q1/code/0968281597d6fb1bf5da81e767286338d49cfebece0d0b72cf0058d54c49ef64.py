import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    channels, width, pad,
    total,
    BLOCK: tl.constexpr,
):
    out_len = width + 2 * pad
    row_len_in = width
    start = tl.program_id(0) * BLOCK
    num_progs = tl.num_programs(0)
    stride = num_progs * BLOCK
    off = start
    while off < total:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        # flat output index -> (row, col)
        row = idx // out_len
        col = idx - row * out_len
        # source column in input, clamped for replication padding
        src_col = col - pad
        src_col = tl.where(src_col < 0, 0, src_col)
        src_col = tl.where(src_col >= width, width - 1, src_col)
        src_idx = row * row_len_in + src_col
        vals = tl.load(x_ptr + src_idx, mask=mask, other=0)
        tl.store(out_ptr + idx, vals, mask=mask)
        off += stride


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        pad = self.padding_size
        out_len = width + 2 * pad
        out = torch.empty((batch, channels, out_len), device=x.device, dtype=x.dtype)
        total = batch * channels * out_len
        BLOCK = 1024
        _replication_pad1d_kernel[(256,)](
            x, out, channels, width, pad, total,
            BLOCK=BLOCK,
        )
        return out
