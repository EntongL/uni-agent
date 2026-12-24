import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(
    x_ptr,
    out_ptr,
    C,
    H,
    W,
    HW,
    BLOCK: tl.constexpr,
):
    # x is (..., C, H, W); only the last two dims are the spatial grid.
    # Each (..., c) spatial plane of size H*W is multiplied elementwise by
    # grid_x * grid_y, where:
    #   grid_x[i, j] = linspace(-1, 1, W)[i]  (depends on row i, in [0, H))
    #   grid_y[i, j] = linspace(-1, 1, H)[j]  (depends on col j, in [0, W))
    # Flatten x to N = C*H*W and loop tiles of BLOCK with a fixed program count.
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    N = C * HW

    for base in range(pid0 * BLOCK, N, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        # spatial coordinate within the (H, W) plane
        hw = offs % HW
        i = hw // W
        j = hw % W
        gx = -1.0 + 2.0 * (i.to(tl.float32) / (W - 1).to(tl.float32))
        gy = -1.0 + 2.0 * (j.to(tl.float32) / (H - 1).to(tl.float32))
        x = tl.load(x_ptr + offs, mask=mask)
        scale = (gx * gy).to(x.dtype)
        tl.store(out_ptr + offs, x * scale, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        H = self.grid_shape[0]
        W = self.grid_shape[1]
        HW = H * W
        out = torch.empty_like(x)
        C = x.numel() // HW
        BLOCK = 256
        grid = (256,)
        _meshgrid_linspace_kernel[grid](x, out, C, H, W, HW, BLOCK=BLOCK)
        return out
