import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_norm_kernel(x_ptr, y_ptr, out_ptr, n_x, n_y,
                          BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    pid = tl.program_id(0)
    # grid over x dimension tiles
    x_start = pid * BLOCK_X
    x_off = x_start + tl.arange(0, BLOCK_X)
    x_mask = x_off < n_x
    x_vals = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)
    y_off = tl.arange(0, BLOCK_Y)
    y_mask = y_off < n_y
    y_vals = tl.load(y_ptr + y_off, mask=y_mask, other=0.0)
    # x_grid[i, j] = x[i], y_grid[i, j] = y[j]
    # norm = sqrt(x[i]^2 + y[j]^2)
    x_sq = tl.broadcast_to(x_vals * x_vals, (BLOCK_X, BLOCK_Y))
    y_sq = tl.broadcast_to(y_vals * y_vals, (BLOCK_X, BLOCK_Y))
    result = tl.sqrt(x_sq + y_sq)
    out_off = x_off[:, None] * n_y + y_off[None, :]
    out_mask = x_mask[:, None] & y_mask[None, :]
    tl.store(out_ptr + out_off, result, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super(ModelNew, self).__init__()
        self.dimension = dimension

    def forward(self, x, y):
        n_x = x.shape[0]
        n_y = y.shape[0]
        out = torch.empty((n_x, n_y), device=x.device, dtype=torch.float32)
        BLOCK_X = 16
        BLOCK_Y = 16
        grid = ((n_x + BLOCK_X - 1) // BLOCK_X,)
        _meshgrid_norm_kernel[grid](x, y, out, n_x, n_y,
                                    BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)
        return out
