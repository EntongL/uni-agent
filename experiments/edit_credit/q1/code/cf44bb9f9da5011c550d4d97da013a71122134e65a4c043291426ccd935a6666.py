import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr,
                      N, C, H, W,
                      TILE: tl.constexpr):
    # Fixed grid of 256 programs; each loops over tiles of the flattened
    # (C, H, W) spatial index space for a fixed batch element.
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    n = pid % N
    spatial = C * H * W
    # global linear index over spatial elements for batch n
    base = n * spatial

    # Each program handles a contiguous chunk of spatial indices.
    total = spatial
    # number of tiles per program
    iters = tl.cdiv(total, num_prog * TILE)

    tile = 0
    while tile < iters:
        # linear spatial index offset for this program+tile
        g0 = (pid * iters + tile) * TILE
        offs = g0 + tl.arange(0, TILE)
        mask = offs < total

        # offs is linear over (C, H, W) in row-major: c*H*W + h*W + w
        c = offs // (H * W)
        rem = offs % (H * W)
        h = rem // W
        w = rem % W

        # roll shifts: dim2 by +1 (H), dim3 by +2 (W)
        # out[c,h,w] = x[c, (h-1)%H, (w-2)%W]
        sh = (h - 1) % H
        sw = (w - 2) % W

        src_off = c * (H * W) + sh * W + sw
        xval = tl.load(x_ptr + base + src_off, mask=mask)
        yval = tl.math.tanh(xval)
        tl.store(out_ptr + base + offs, yval, mask=mask)

        tile += 1


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        TILE = 1024
        _roll_tanh_kernel[(256,)](x, out, N, C, H, W, TILE=TILE)
        return out
