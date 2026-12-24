import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, H, W, gxh, gxy, gy0, gyy, BLOCK: tl.constexpr):
    # x, out: (*M, H, W) contiguous. H = grid_shape[0], W = grid_shape[1].
    # result[i, j] = x[..., i, j] * gx[i] * gy[j]
    # gx = linspace(-1, 1, W) indexed by i (row): gx[i] = gxh + i*gxy
    # gy = linspace(-1, 1, H) indexed by j (col): gy[j] = gy0 + j*gyy
    pid_m = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    offs = tl.arange(0, BLOCK)
    base = pid_m * H * W + i * W + j
    gx_i = gxh + i * gxy
    gy_j = gy0 + j * gyy
    val = tl.load(x_ptr + base + offs) * gx_i * gy_j
    tl.store(out_ptr + base + offs, val)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        H = self.grid_shape[0]
        W = self.grid_shape[1]
        out = torch.empty_like(x)
        # gx = linspace(-1, 1, W), gy = linspace(-1, 1, H)
        gxh, gxy = -1.0, (2.0 / (W - 1) if W > 1 else 0.0)
        gy0, gyy = -1.0, (2.0 / (H - 1) if H > 1 else 0.0)
        # x shape: (*M, H, W)
        M = x.numel() // (H * W)
        BLOCK = 64
        _meshgrid_linspace_kernel[(M, H, W)](x, out, H, W, gxh, gxy, gy0, gyy, BLOCK=BLOCK)
        return out
