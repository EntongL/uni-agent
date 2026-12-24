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
    store_mask = offs < Lp

    # Mask-free gather of the padded range straight from the input:
    #   lane o < 2            -> left pad, reads input element 0 (later zeroed)
    #   lane 2 <= o < 2+L     -> input element (o - 2)  (the real ReLU region)
    #   lane o >= 2+L         -> right pad, reads input element L-1 (later zeroed)
    # Every gathered address stays in-bounds for any L >= 1, so no masked
    # load / `other` / `where` is needed (those mis-behaved for edge lanes
    # on the CANN/Ascend backend).  Padded lanes are then forced to 0 with a
    # cheap scalar compare.
    src = offs - 2
    src = tl.maximum(src, 0)
    src = tl.minimum(src, L - 1)
    x = tl.load(x_ptr + base_in + src)
    x = tl.maximum(x, 0.0)
    is_pad = (offs < 2) | (offs >= 2 + L)
    x = tl.where(is_pad, 0.0, x)

    tl.store(out_ptr + base_out + offs, x, mask=store_mask)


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
