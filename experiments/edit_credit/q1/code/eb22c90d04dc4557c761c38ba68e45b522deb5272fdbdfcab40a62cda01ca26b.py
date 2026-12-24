import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sin_kernel(X_ptr, Y_ptr, Out_ptr,
                         size_x, size_y,
                         BLOCK_SX: tl.constexpr, BLOCK_SY: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    offs_x = pid_x * BLOCK_SX + tl.arange(0, BLOCK_SX)
    offs_y = pid_y * BLOCK_SY + tl.arange(0, BLOCK_SY)

    mask_x = offs_x < size_x
    mask_y = offs_y < size_y

    # Load x values: shape (BLOCK_SX,)
    x_vals = tl.load(X_ptr + offs_x, mask=mask_x, other=0.0)
    # Load y values: shape (BLOCK_SY,)
    y_vals = tl.load(Y_ptr + offs_y, mask=mask_y, other=0.0)

    # Compute sin values
    sin_x = tl.sin(x_vals)  # (BLOCK_SX,)
    sin_y = tl.sin(y_vals)  # (BLOCK_SY,)

    # Reshape to column and row vectors for broadcasting
    sin_x_col = tl.reshape(sin_x, (BLOCK_SX, 1))  # (BLOCK_SX, 1)
    sin_y_row = tl.reshape(sin_y, (1, BLOCK_SY))  # (1, BLOCK_SY)
    result = sin_x_col + sin_y_row  # (BLOCK_SX, BLOCK_SY) via broadcast

    # 2D output offsets
    out_row_offs = tl.reshape(offs_x.to(tl.int64) * size_y, (BLOCK_SX, 1))
    out_col_offs = tl.reshape(offs_y.to(tl.int64), (1, BLOCK_SY))
    out_2d_offs = out_row_offs + out_col_offs  # (BLOCK_SX, BLOCK_SY)

    # 2D mask: AND of row and column masks
    mask_x_2d = tl.reshape(mask_x, (BLOCK_SX, 1))  # (BLOCK_SX, 1)
    mask_y_2d = tl.reshape(mask_y, (1, BLOCK_SY))  # (1, BLOCK_SY)
    mask_2d = mask_x_2d & mask_y_2d  # (BLOCK_SX, BLOCK_SY)

    tl.store(Out_ptr + out_2d_offs, result, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_x, size_y), dtype=x.dtype, device=x.device)

        BLOCK_SX = triton.next_power_of_2(size_x)
        BLOCK_SY = triton.next_power_of_2(size_y)

        grid = (triton.cdiv(size_x, BLOCK_SX), triton.cdiv(size_y, BLOCK_SY))
        _meshgrid_sin_kernel[grid](x, y, out, size_x, size_y,
                                   BLOCK_SX=BLOCK_SX, BLOCK_SY=BLOCK_SY)
        return out
