import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(x_ptr, out_ptr,
                       C, L, Lp,
                       BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < Lp

    # left pad of 2 on the sequence (last) dim
    valid = (offs >= 2) & (offs < 2 + L)
    src_idx = offs - 2

    x_idx = row * L + src_idx
    x = tl.load(x_ptr + x_idx, mask=mask & valid, other=0.0)
    x = tl.maximum(x, 0.0)
    x = tl.where(valid, x, 0.0)

    out_idx = row * Lp + offs
    tl.store(out_ptr + out_idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        Lp = L + 4
        out = torch.empty((B, C, Lp), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (B * C,)
        _relu_pad1d_kernel[grid](x, out, C, L, Lp, BLOCK_SIZE=BLOCK_SIZE)
        return out
