import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, H, W, gxh, gxy, gy0, gyy, BLOCK: tl.constexpr):
    # x, out: (*M, H, W) contiguous. H = grid_shape[0], W = grid_shape[1].
    # grid_x from linspace(-1,1,W) -> depends on j (last axis): gx_j = gxh + j*gxy
    # grid_y from linspace(-1,1,H) -> depends on i (row axis):  gy_i = gy0 + i*gyy
    # result[i, j] = x[..., i, j] * gx_j * gy_i
    pid_m = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    offs = tl.arange(0, BLOCK)
    base = pid_m * H * W + i * W + j
    gx_j = gxh + j * gxy
    gy_i = gy0 + i * gyy
    val = tl.load(x_ptr + base + offs) * gx_j * gy_i
    tl.store(out_ptr + base + offs, val)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        H = self.grid_shape[0]
        W = self.grid_shape[1]
        out = torch.empty_like(x)
        # grid_x = linspace(-1,1,W) depends on j; grid_y = linspace(-1,1,H) depends on i
        gxh, gxy = -1.0, (2.0 / (W - 1) if W > 1 else 0.0)
        gy0, gyy = -1.0, (2.0 / (H - 1) if H > 1 else 0.0)
        M = x.numel() // (H * W)
        BLOCK = 64
        _meshgrid_linspace_kernel[(M, H, W)](x, out, H, W, gxh, gxy, gy0, gyy, BLOCK=BLOCK)
        return out
