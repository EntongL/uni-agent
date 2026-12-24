import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_scale_kernel(x_ptr, out_ptr, grid_rows, grid_cols,
                            x_numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # element index in the flattened [1, 3, R, C] tensor
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < x_numel
    # spatial coords: last two dims are (R, C)
    c = idx % grid_cols
    r = (idx // grid_cols) % grid_rows
    # linspace(-1, 1, n) values
    if grid_cols > 1:
        gx = -1.0 + 2.0 * (c.to(tl.float32) / (grid_cols - 1))
    else:
        gx = tl.zeros((BLOCK,), dtype=tl.float32)
    if grid_rows > 1:
        gy = -1.0 + 2.0 * (r.to(tl.float32) / (grid_rows - 1))
    else:
        gy = tl.zeros((BLOCK,), dtype=tl.float32)
    x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    result = x * gx * gy
    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        grid_rows, grid_cols = self.grid_shape
        out = torch.empty_like(x)
        x_numel = x.numel()
        BLOCK = 1024
        grid = ((x_numel + BLOCK - 1) // BLOCK,)
        _meshgrid_scale_kernel[grid](
            x, out, grid_rows, grid_cols, x_numel, BLOCK=BLOCK,
        )
        return out
