import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(x_ptr, out_ptr,
                       B, C, L, Lp,
                       NUM_ROWS,
                       BLOCK_SIZE: tl.constexpr):
    # Each program handles one (b, c) row of the sequence dim.
    row = tl.program_id(0)
    b = row // C
    c = row % C
    base_in = (b * C + c) * L
    base_out = (b * C + c) * Lp

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < Lp

    # left pad of 2 on the sequence (last) dim, right pad of 2
    valid = (offs >= 2) & (offs < 2 + L)
    src_idx = offs - 2

    # guard every input lane so no lane ever reads out of bounds,
    # even when BLOCK_SIZE >> Lp (small sequence lengths)
    load_mask = (src_idx >= 0) & (src_idx < L)
    x = tl.load(x_ptr + base_in + src_idx, mask=load_mask, other=0.0)
    x = tl.maximum(x, 0.0)
    x = tl.where(valid, x, 0.0)

    tl.store(out_ptr + base_out + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        Lp = L + 4
        out = torch.empty((B, C, Lp), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        NUM_ROWS = B * C
        grid = (NUM_ROWS,)
        _relu_pad1d_kernel[grid](x, out, B, C, L, Lp, NUM_ROWS, BLOCK_SIZE=BLOCK_SIZE)
        return out
