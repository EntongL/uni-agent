import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(x_ptr, out_ptr,
                       B, C, L, Lp,
                       NUM_ROWS,
                       BLOCK_SIZE: tl.constexpr):
    # One program per (b, c) row of the sequence dim.
    row = tl.program_id(0)
    b = row // C
    c = row % C
    base_in = (b * C + c) * L
    base_out = (b * C + c) * Lp

    offs = tl.arange(0, BLOCK_SIZE)
    # Plain contiguous, fully in-bounds load of the row's L elements:
    #   - no masked-load `other`, no `where` (both mis-behave on the
    #     CANN/Ascend Triton backend for edge lanes, which zeroed a handful
    #     of pad-adjacent interior positions and failed correctness).
    #   - offs < L, so every address is valid for any L >= 1.
    in_mask = offs < L
    x = tl.load(x_ptr + base_in + offs, mask=in_mask)
    x = tl.maximum(x, 0.0)

    # Store the ReLU region at the +2 padded offset.  The 2 left / 2 right
    # pad lanes are never written; the output buffer is pre-zeroed so they
    # read back as 0, matching ConstantPad1d((2, 2), value=0.0).
    out_mask = (offs + 2) < Lp
    tl.store(out_ptr + base_out + offs + 2, x, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        Lp = L + 4
        out = torch.zeros((B, C, Lp), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        NUM_ROWS = B * C
        grid = (NUM_ROWS,)
        _relu_pad1d_kernel[grid](x, out, B, C, L, Lp, NUM_ROWS, BLOCK_SIZE=BLOCK_SIZE)
        return out
