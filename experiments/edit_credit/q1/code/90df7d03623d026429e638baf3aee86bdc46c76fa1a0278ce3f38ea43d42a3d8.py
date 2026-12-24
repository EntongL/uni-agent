import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(x_ptr, out_ptr,
                              B, C, W, P,
                              BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)

    OW = W + 2 * P
    row = offs // OW
    col = offs % OW
    mask = row < (B * C)

    b = row // C
    c = row % C

    # source index in original width, clamped to [0, W-1]
    src = col - P
    src = tl.maximum(0, tl.minimum(W - 1, src))

    in_ptr = x_ptr + (b * C + c) * W + src
    vals = tl.load(in_ptr, mask=mask)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        P = self.padding_size
        OW = W + 2 * P
        out = torch.empty((B, C, OW), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        n = B * C * OW
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _replication_pad1d_kernel[grid](x, out, B, C, W, P, BLOCK_SIZE=BLOCK_SIZE)
        return out
