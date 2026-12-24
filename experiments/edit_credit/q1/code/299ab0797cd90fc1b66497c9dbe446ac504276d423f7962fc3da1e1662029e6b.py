import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sin_kernel(X_ptr, Y_ptr, Out_ptr,
                         size_x, size_y,
                         BLOCK_SIZE_X: tl.constexpr,
                         BLOCK_SIZE_Y: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    offs_x = pid_x * BLOCK_SIZE_X + tl.arange(0, BLOCK_SIZE_X)
    offs_y = pid_y * BLOCK_SIZE_Y + tl.arange(0, BLOCK_SIZE_Y)

    mask_x = offs_x < size_x
    mask_y = offs_y < size_y

    # Load x values: shape (BLOCK_SIZE_X, 1)
    x_vals = tl.load(X_ptr + offs_x, mask=mask_x, other=0.0)
    x_vals = x_vals[:, tl.newaxis]  # (BLOCK_SIZE_X, 1)

    # Load y values: shape (1, BLOCK_SIZE_Y)
    y_vals = tl.load(Y_ptr + offs_y, mask=mask_y, other=0.0)
    y_vals = y_vals[tl.newaxis, :]  # (1, BLOCK_SIZE_Y)

    # Compute sin(x[i]) + sin(y[j]) via broadcasting
    result = tl.sin(x_vals) + tl.sin(y_vals)  # (BLOCK_SIZE_X, BLOCK_SIZE_Y)

    # Store to output
    out_ptrs = Out_ptr + offs_x[:, tl.newaxis] * size_y + offs_y[tl.newaxis, :]
    mask_2d = mask_x[:, tl.newaxis] & mask_y[tl.newaxis, :]
    tl.store(out_ptrs, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_x, size_y), dtype=x.dtype, device=x.device)

        BLOCK_SIZE_X = triton.next_power_of_2(size_x)
        BLOCK_SIZE_Y = triton.next_power_of_2(size_y)

        grid = (triton.cdiv(size_x, BLOCK_SIZE_X), triton.cdiv(size_y, BLOCK_SIZE_Y))
        _meshgrid_sin_kernel[grid](x, y, out, size_x, size_y,
                                   BLOCK_SIZE_X=BLOCK_SIZE_X,
                                   BLOCK_SIZE_Y=BLOCK_SIZE_Y)
        return out
