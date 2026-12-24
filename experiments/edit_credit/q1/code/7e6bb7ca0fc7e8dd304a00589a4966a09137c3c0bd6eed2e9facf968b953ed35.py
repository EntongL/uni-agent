import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(
    x_ptr, out_ptr,
    B, H, W,
    s0, s1,
    BLOCK_SIZE: tl.constexpr,
):
    # torch.roll(x, shifts=(s0, s1), dims=(0, 1))  ->  out[o0,o1,j] = x[(o0-s0)%B,(o1-s1)%H,j]
    #
    # Layout is contiguous: flat index = ((o0*H + o1)*W + j).  N = B*H*W is a multiple of
    # BLOCK_SIZE (256), so a 256-wide contiguous block needs no tail mask and there is no
    # 128->256 padding.  For each output element we recover its (o0,o1,j), map to the
    # rolled source element, and copy one contiguous tile.  Per-element div/mod is used
    # (integer, exact); no integer-cast of the shift scalars is performed.
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    j = offs % W
    q = offs // W
    o1 = q % H
    o0 = q // H

    i0 = (o0 - s0) % B
    i1 = (o1 - s1) % H

    src = (i0 * H + i1) * W + j

    val = tl.load(x_ptr + src)
    tl.store(out_ptr + offs, val)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        s0 = self.shift[0]
        s1 = self.shift[1]
        out = torch.empty_like(x)

        N = B * H * W
        BLOCK_SIZE = 256
        grid = (N // BLOCK_SIZE,)

        _roll_kernel[grid](
            x, out,
            B, H, W,
            s0, s1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
