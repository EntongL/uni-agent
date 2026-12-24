import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr,
    out_ptr,
    B, C, W, P,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)

    out_w = P + W + P
    col_start = col * BLOCK_SIZE
    col_idx = col_start + tl.arange(0, BLOCK_SIZE)
    mask = col_idx < out_w

    # map padded column -> source column (replicate edges)
    src = col_idx - P
    src = tl.maximum(src, 0)
    src = tl.minimum(src, W - 1)

    x_row_ptr = x_ptr + row * W + src
    out_row_ptr = out_ptr + row * out_w + col_idx

    val = tl.load(x_row_ptr, mask=mask)
    tl.store(out_row_ptr, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        P = self.padding_size
        out_w = P + W + P
        out = torch.empty((B * C, out_w), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 256
        grid = (B * C, triton.cdiv(out_w, BLOCK_SIZE))
        _replication_pad1d_kernel[grid](x, out, B, C, W, P, BLOCK_SIZE=BLOCK_SIZE)

        return out.view(B, C, out_w)
