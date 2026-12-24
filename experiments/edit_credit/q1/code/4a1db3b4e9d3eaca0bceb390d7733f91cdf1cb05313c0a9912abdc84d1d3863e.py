import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(
    x_ptr, out_ptr,
    B, H, W,
    s0, s1,
    NT,             # number of contiguous tiles = N // BLOCK_SIZE
    BLOCK_SIZE: tl.constexpr,
):
    # torch.roll(x, shifts=(s0, s1), dims=(0, 1))  ->  out[o0,o1,j] = x[(o0-s0)%B,(o1-s1)%H,j]
    #
    # Layout is contiguous: flat index = ((o0*H + o1)*W + j);  N = B*H*W.
    # Fixed grid of 256 programs (not a function of N); each program loops over its
    # assigned contiguous BLOCK_SIZE tiles (256 divides W, so a tile stays inside one
    # (o0,o1) row; N % BLOCK_SIZE == 0, so no tail mask is needed).  For each element the
    # rolled source index is recovered via exact integer div/mod and copied.
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    t0 = pid0
    while t0 < NT:
        offs = t0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

        j = offs % W
        q = offs // W
        o1 = q % H
        o0 = q // H

        i0 = (o0 - s0) % B
        i1 = (o1 - s1) % H

        src = (i0 * H + i1) * W + j

        val = tl.load(x_ptr + src)
        tl.store(out_ptr + offs, val)

        t0 += nprog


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
        NT = N // BLOCK_SIZE
        grid = (256,)

        _roll_kernel[grid](
            x, out,
            B, H, W,
            s0, s1,
            NT,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
