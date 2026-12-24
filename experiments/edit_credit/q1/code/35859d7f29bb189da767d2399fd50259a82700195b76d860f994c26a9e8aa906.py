import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, H, W, num_rows, num_cols):
    # x shape: (1, 3, H, W) -> treat as (3, H, W) contiguous
    # output[i, h, w] = x[i, h, w] * grid_x[h, w] * grid_y[h, w]
    # grid_x from linspace(-1,1,W) along w; grid_y from linspace(-1,1,H) along h
    pid = tl.program_id(0)
    # each program handles one row h of the H x W spatial grid, for all 3 channels
    h = pid
    if h < num_rows:
        # grid_y value for this row
        if num_rows == 1:
            gy = -1.0
        else:
            gy = -1.0 + (2.0 * h) / (num_rows - 1)
        # load the 3 x W row for this h
        w = tl.arange(0, 64)
        mask = w < num_cols
        if num_cols == 1:
            gx = -1.0
        else:
            gx = -1.0 + (2.0 * w) / (num_cols - 1)
        # x layout: (3, H, W), element (c, h, w) at index c*H*W + h*W + w
        for c in range(3):
            base = c * num_rows * num_cols + h * num_cols
            vals = tl.load(x_ptr + base + w, mask=mask, other=0.0)
            result = vals * gx * gy
            tl.store(out_ptr + base + w, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        H, W = self.grid_shape[0], self.grid_shape[1]
        _meshgrid_linspace_kernel[(H,)](
            x, out, H, W, H, W,
        )
        return out
