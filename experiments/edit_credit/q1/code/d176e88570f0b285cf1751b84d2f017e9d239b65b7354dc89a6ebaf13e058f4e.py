import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, H, W, N):
    # x shape: (1, 3, H, W); N = H * W per channel
    # grid_x depends on column (W dim): linspace(-1,1,W)
    # grid_y depends on row (H dim): linspace(-1,1,H)
    # out = x * grid_x[col] * grid_y[row]
    # Each program handles one (channel, row) and loops over columns
    pid = tl.program_id(0)
    channel = pid // H
    row = pid % H
    # grid_y value for this row
    if H == 1:
        gy = 1.0
    else:
        gy = -1.0 + (2.0 * row) / (H - 1)
    # loop over columns in tiles
    col = 0
    while col < W:
        col_off = col + tl.arange(0, 128)
        mask = col_off < W
        if W == 1:
            gx = 1.0
        else:
            gx = -1.0 + (2.0 * col_off) / (W - 1)
        # x index: channel * N + row * W + col
        x_val = tl.load(x_ptr + channel * N + row * W + col_off, mask=mask, other=0.0)
        result = x_val * gx * gy
        tl.store(out_ptr + channel * N + row * W + col_off, result, mask=mask)
        col += 128


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        x = x.contiguous()
        H, W = self.grid_shape
        N = H * W
        out = torch.empty_like(x)
        grid = (3 * H,)
        _meshgrid_linspace_kernel[grid](x, out, H, W, N)
        return out
