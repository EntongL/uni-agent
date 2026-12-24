import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    channels, width, pad,
    BLOCK_W: tl.constexpr,
):
    batch = tl.program_id(0)
    ch = tl.program_id(1)
    out_len = width + 2 * pad
    out_row = out_ptr + (batch * channels + ch) * out_len
    in_row = x_ptr + (batch * channels + ch) * width

    offs = tl.arange(0, BLOCK_W)
    mask = offs < out_len
    # map output index -> input index (clamped for replication)
    src = tl.minimum(tl.maximum(offs - pad, 0), width - 1)
    vals = tl.load(in_row + src, mask=mask, other=0)
    tl.store(out_row + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        pad = self.padding_size
        out = torch.empty((batch, channels, width + 2 * pad), device=x.device, dtype=x.dtype)
        out_len = width + 2 * pad
        BLOCK_W = max(triton.next_power_of_2(out_len), 16)
        _replication_pad1d_kernel[(batch, channels)](
            x, out, channels, width, pad, BLOCK_W=BLOCK_W,
        )
        return out
