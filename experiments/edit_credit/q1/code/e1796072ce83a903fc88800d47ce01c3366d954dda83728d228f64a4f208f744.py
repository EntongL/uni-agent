import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr,
                                 dim0, dim1, dim2, dim3,
                                 BLOCK: tl.constexpr):
    # Each program handles a block of the last two dims for one (n, c) slice
    n = tl.program_id(0)
    c = tl.program_id(1)
    # tile index over dim2 x dim3
    tile = tl.program_id(2)

    # total elements in the 2D slice
    # we process a BLOCK x BLOCK tile
    rows = tile // dim3
    cols = tile % dim3

    offs_r = rows * BLOCK + tl.arange(0, BLOCK)
    offs_c = cols * BLOCK + tl.arange(0, BLOCK)

    mask_r = offs_r < dim2
    mask_c = offs_c < dim3
    mask = mask_r[:, None] & mask_c[None, :]

    # base offset for this (n, c) slice
    base = (n * dim1 + c) * dim2 * dim3

    # load x and y tiles
    x_tile = tl.load(x_ptr + base + offs_r[:, None] * dim3 + offs_c[None, :],
                     mask=mask, other=0.0)
    y_tile = tl.load(y_ptr + base + offs_r[:, None] * dim3 + offs_c[None, :],
                     mask=mask, other=0.0)

    # grid coordinates: grid_x = offs_r (arange over dim2), grid_y = offs_c (arange over dim3)
    grid_x = offs_r[:, None].to(tl.float32)
    grid_y = offs_c[None, :].to(tl.float32)

    # out = relu(y + grid_y)  (x + grid_x is computed but overwritten by y + grid_y per reference)
    # Reference: out = x + grid_x; out = y + grid_y; out = relu(out)
    # So the final result is relu(y + grid_y)
    result = y_tile + grid_y
    result = tl.maximum(result, 0.0)

    tl.store(out_ptr + base + offs_r[:, None] * dim3 + offs_c[None, :],
             result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super(ModelNew, self).__init__()
        self.device = device

    def forward(self, x, y):
        out = torch.empty_like(y)
        dim0, dim1, dim2, dim3 = x.shape
        BLOCK = 32
        tiles_per_dim = (dim2 + BLOCK - 1) // BLOCK
        grid = (dim0, dim1, tiles_per_dim * tiles_per_dim)
        _meshgrid_arange_relu_kernel[grid](
            x, y, out, dim0, dim1, dim2, dim3,
            BLOCK=BLOCK,
        )
        return out
