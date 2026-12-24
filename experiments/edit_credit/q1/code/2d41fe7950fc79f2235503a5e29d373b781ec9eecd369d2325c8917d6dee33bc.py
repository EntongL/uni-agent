import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr, width, out_width, pad_left,
    n_rows, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < out_width
    # map output col -> input col (replicate edges)
    src = cols - pad_left
    src = tl.minimum(tl.maximum(src, 0), width - 1)
    vals = tl.load(x_ptr + row * width + src, mask=mask, other=0)
    tl.store(out_ptr + row * out_width + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        pad_left = self.padding_size
        pad_right = self.padding_size
        out_width = x.shape[2] + pad_left + pad_right
        n_rows = x.shape[0] * x.shape[1]
        x_flat = x.reshape(n_rows, x.shape[2])
        out = torch.empty((x.shape[0], x.shape[1], out_width), dtype=x.dtype, device=x.device)
        out_flat = out.reshape(n_rows, out_width)
        BLOCK = 256
        grid = (n_rows, (out_width + BLOCK - 1) // BLOCK)
        _replication_pad1d_kernel[grid](
            x_flat, out_flat, x.shape[2], out_width, pad_left, n_rows,
            BLOCK=BLOCK,
        )
        return out
