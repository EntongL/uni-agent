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
    # torch.roll(x, shifts=(s0, s1), dims=(0, 1))
    #   out[o0, o1, j] = x[(o0 - s0) % B, (o1 - s1) % H, j]
    # Contiguous elementwise form: one program per contiguous BLOCK_SIZE tile.
    # N = B*H*W is divisible by BLOCK_SIZE, so no tail mask is needed.
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    j = offs % W
    q = offs // W
    o1 = q % H
    o0 = q // H

    i0 = (o0 - s0) % B
    i1 = (o1 - s1) % H

    dst = offs
    src = (i0 * H + i1) * W + j

    val = tl.load(x_ptr + src)
    tl.store(out_ptr + dst, val)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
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
