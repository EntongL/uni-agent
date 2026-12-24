import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr,
    out_ptr,
    W,
    Wp,
    CW,
    CWp,
    BLOCK_SIZE: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    row = pid0
    col_base = pid1 * BLOCK_SIZE
    offs = col_base + tl.arange(0, BLOCK_SIZE)
    mask = offs < Wp

    # source column index with edge clamping (contiguous along W)
    src = tl.maximum(tl.minimum(offs, W - 1), 0)

    x_idx = row * W + src
    o_idx = row * Wp + offs

    val = tl.load(x_ptr + x_idx, mask=mask)
    tl.store(out_ptr + o_idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        p = self.padding_size
        Wp = W + 2 * p
        out = torch.empty((B, C, Wp), device=x.device, dtype=x.dtype)
        BC = B * C
        BLOCK_SIZE = 256
        grid = (BC, triton.cdiv(Wp, BLOCK_SIZE))
        _replication_pad1d_kernel[grid](x, out, W, Wp, W * C, Wp * C, BLOCK_SIZE=BLOCK_SIZE)
        return out
