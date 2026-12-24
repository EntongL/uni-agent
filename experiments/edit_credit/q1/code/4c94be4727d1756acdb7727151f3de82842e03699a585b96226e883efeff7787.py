import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(x, out,
                              width, out_width,
                              BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # One program handles one full (batch, channel) row of the flattened tensor.
    # No 2-D base offsets are computed; each row is a contiguous 1-D slice.
    x_row = x + pid * width
    out_row = out + pid * out_width

    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, out_width, BLOCK_SIZE):
        idx = start + offs
        # source index: replicate the left pad (index 0) and right pad (width-1)
        src = tl.minimum(tl.maximum(idx, 0), width - 1)
        mask = idx < out_width
        vals = tl.load(x_row + src, mask=mask)
        tl.store(out_row + idx, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        p = self.padding_size
        out_width = width + 2 * p
        n = batch * channels
        # Flatten to 1-D contiguous rows so the kernel indexes with a single
        # per-row offset (robust on NPU, no 2-D stride arithmetic).
        x_flat = x.reshape(n, width).contiguous()
        out_flat = torch.empty((n, out_width), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        _replication_pad1d_kernel[(n,)](
            x_flat, out_flat,
            width, out_width, BLOCK_SIZE=BLOCK_SIZE)
        return out_flat.reshape(batch, channels, out_width)
