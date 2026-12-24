import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_logical_or_kernel(
    X, Y, OUT,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    LOOP_TILES: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    # each program handles LOOP_TILES consecutive blocks of BLOCK_SIZE elems
    # starting at block_start, stepping by num_programs*BLOCK_SIZE is NOT what we do;
    # instead we tile over the whole range with a strided loop across programs.
    base = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # element offset for this thread tile
    offs_local = tl.arange(0, BLOCK_SIZE)

    for it in tl.range(0, LOOP_TILES):
        # global block index for this iteration
        gblk = base + it * num_progs
        offs = gblk * BLOCK_SIZE + offs_local
        mask = offs < n_elements
        xv = tl.load(X + offs, mask=mask, other=0.0)
        yv = tl.load(Y + offs, mask=mask, other=0.0)

        cx = tl.cos(xv)
        sx = tl.sin(xv)
        cy = tl.cos(yv)
        sy = tl.sin(yv)

        # polar_x = x * (cos y + i sin y)  -> nonzero iff (x*cos y != 0) or (x*sin y != 0)
        pxr = xv * cy
        pxi = xv * sy
        # polar_y = y * (cos x + i sin x)  -> nonzero iff (y*cos x != 0) or (y*sin x != 0)
        pyr = yv * cx
        pyi = yv * sx

        px_nz = (pxr != 0.0) | (pxi != 0.0)
        py_nz = (pyr != 0.0) | (pyi != 0.0)
        res = (px_nz | py_nz)

        tl.store(OUT + offs, res, mask=mask)


def _next_pow2(n):
    r = 1
    while r < n:
        r <<= 1
    return r


class ModelNew(nn.Module):
    def __init__(self, polar_input1, polar_input2):
        super().__init__()
        self.polar_input1 = polar_input1
        self.polar_input2 = polar_input2

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()

        BLOCK_SIZE = 1024
        NUM_PROGS = 256
        total_blocks = _next_pow2((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE)
        # loop tiles per program
        loop_tiles = (total_blocks + NUM_PROGS - 1) // NUM_PROGS
        if loop_tiles < 1:
            loop_tiles = 1

        _polar_logical_or_kernel[(NUM_PROGS,)](
            x, y, out,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
            LOOP_TILES=loop_tiles,
        )
        return out
