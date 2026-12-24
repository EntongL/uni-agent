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

    # Load x values: shape (BLOCK_SX, 1)
    x_vals = tl.load(X_ptr + offs_x, mask=mask_x, other=0.0)
    x_vals = x_vals[:, tl.newaxis]

    # Load y values: shape (1, BLOCK_SY)
    y_vals = tl.load(Y_ptr + offs_y, mask=mask_y, other=0.0)
    y_vals = y_vals[tl.newaxis, :]

    # Compute sin(x) + sin(y) broadcast to (BLOCK_SX, BLOCK_SY)
    result = tl.sin(x_vals) + tl.sin(y_vals)

    # Store output
    out_ptrs = Out_ptr + offs_x[:, tl.newaxis] * size_y + offs_y[tl.newaxis, :]
    mask_2d = mask_x[:, tl.newaxis] & mask_y[tl.newaxis, :]
    tl.store(out_ptrs, result, mask=mask_2d)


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
