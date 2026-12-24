import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(x_ptr, out_ptr, in_channels, spatial, batch, BLOCK_S: tl.constexpr, BLOCK_BC: tl.constexpr):
    # Grid: (batch * in_channels, ) programs
    # Each program handles one (b, c) pair and loops over spatial
    bc = tl.program_id(0)
    b = bc // in_channels
    c = bc % in_channels

    # Input indices base
    # first_half base: (b * 2*in_channels + c) * spatial
    # second_half base: (b * 2*in_channels + c + in_channels) * spatial
    first_base = (b * 2 * in_channels + c) * spatial
    second_base = (b * 2 * in_channels + c + in_channels) * spatial
    out_base = bc * spatial

    for s_offset in range(0, spatial, BLOCK_S):
        s_idx = s_offset + tl.arange(0, BLOCK_S)
        mask = s_idx < spatial

        a = tl.load(x_ptr + first_base + s_idx, mask=mask, other=0.0)
        b_val = tl.load(x_ptr + second_base + s_idx, mask=mask, other=0.0)

        a = tl.log(1.0 + a)
        b_val = tl.log(1.0 + b_val)

        result = a * tl.sigmoid(b_val)
        tl.store(out_ptr + out_base + s_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        spatial = height * width
        in_channels = self.in_channels
        out = torch.empty((batch, in_channels, height, width), device=x.device, dtype=x.dtype)

        BLOCK_S = 1024
        grid = (batch * in_channels, 1, 1)

        _log1p_glu_kernel[grid](
            x, out, in_channels, spatial, batch,
            BLOCK_S=BLOCK_S,
            BLOCK_BC=1,
        )
        return out
