import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr,
    out_ptr,
    W,
    PW,
    Wp,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < Wp

    # source column index with edge clamping
    src = tl.maximum(tl.minimum(offs, W - 1), 0)

    # flattened 2D indexing: (B*C, Wp)
    out_flat = offs // Wp
    col = offs % Wp

    x_idx = out_flat * W + src
    o_idx = out_flat * Wp + col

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
        total = B * C * Wp
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _replication_pad1d_kernel[grid](x, out, W, p, Wp, BLOCK_SIZE=BLOCK_SIZE)
        return out
