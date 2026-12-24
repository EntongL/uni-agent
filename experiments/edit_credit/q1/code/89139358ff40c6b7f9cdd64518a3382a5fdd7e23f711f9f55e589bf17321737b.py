import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, N, H, W):
    """out[n, c, i, j] = x[n, c, i, j] * gx[j] * gy[i]
    gx[j] = -1 + 2*j/(W-1); gy[i] = -1 + 2*i/(H-1)
    """
    nc = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    base = nc * (H * W) + i * W + j
    val = tl.load(x_ptr + base)
    step_x = 2.0 / (W - 1)
    step_y = 2.0 / (H - 1)
    gx = -1.0 + j * step_x
    gy = -1.0 + i * step_y
    tl.store(out_ptr + base, val * gx * gy)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        _meshgrid_linspace_kernel[(N * C, H, W)](x, out, N, H, W)
        return out
