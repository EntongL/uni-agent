import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_ge_kernel(x_ptr, y_ptr, out_ptr,
                        X, Y,
                        BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    bx = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
    by = pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)

    mask_x = bx < X
    mask_y = by < Y

    xv = tl.load(x_ptr + bx, mask=mask_x, other=float('-inf'))
    yv = tl.load(y_ptr + by, mask=mask_y, other=float('inf'))

    # result[i, j] = x[i] >= y[j]
    cmp = xv[:, None] >= yv[None, :]

    optr = out_ptr + bx[:, None] * Y + by[None, :]
    tl.store(optr, cmp, mask=mask_x[:, None] & mask_y[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, meshgrid_dim):
        super().__init__()
        self.input_dim = input_dim
        self.meshgrid_dim = meshgrid_dim

    def forward(self, x, y):
        X = x.shape[0]
        Y = y.shape[0]
        out = torch.empty((X, Y), device=x.device, dtype=torch.bool)
        BLOCK_X = 16
        BLOCK_Y = 16
        grid = (triton.cdiv(X, BLOCK_X), triton.cdiv(Y, BLOCK_Y))
        _meshgrid_ge_kernel[grid](x, y, out, X, Y, BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)
        return out
