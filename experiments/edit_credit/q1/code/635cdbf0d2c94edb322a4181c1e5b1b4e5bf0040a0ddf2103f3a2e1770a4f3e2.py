import torch
import triton
import triton.language as tl


@triton.jit
def _log2_add_kernel(x_ptr, y_ptr, out_ptr, x_stride0, y_stride0, out_stride0,
                     numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    # total tile count across the whole tensor
    total_tiles = tl.cdiv(numel, BLOCK_SIZE)
    tiles_per_prog = tl.cdiv(total_tiles, npg)
    start_tile = pid * tiles_per_prog
    end_tile = tl.minimum(start_tile + tiles_per_prog, total_tiles)
    for t in range(start_tile, end_tile):
        offs = t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        xf = tl.load(x_ptr + offs * x_stride0, mask=mask)
        yf = tl.load(y_ptr + offs * y_stride0, mask=mask)
        res = tl.log2(xf) + yf
        tl.store(out_ptr + offs * out_stride0, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        xflat = x.reshape(-1)
        yflat = y.reshape(-1)
        out = torch.empty_like(xflat)
        numel = xflat.numel()
        BLOCK_SIZE = 1024
        # fixed grid of 256 programs
        grid = 256
        _log2_add_kernel[(grid,)](xflat, yflat, out, 1, 1, 1, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
