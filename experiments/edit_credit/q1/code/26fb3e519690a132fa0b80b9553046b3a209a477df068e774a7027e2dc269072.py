import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sin_kernel(X_ptr, Y_ptr, Out_ptr,
                         size_x, size_y,
                         BLOCK_SY: tl.constexpr):
    pid_x = tl.program_id(0)

    # This program handles row pid_x, all columns
    offs_y = tl.arange(0, BLOCK_SY)
    mask_y = offs_y < size_y

    # Load x value for this row
    x_val = tl.load(X_ptr + pid_x)
    sin_x_val = tl.sin(x_val)  # scalar

    # Load y values: shape (BLOCK_SY,)
    y_vals = tl.load(Y_ptr + offs_y, mask=mask_y, other=0.0)
    sin_y_vals = tl.sin(y_vals)  # (BLOCK_SY,)

    # result[j] = sin_x_val + sin_y_vals[j]
    result = sin_x_val + sin_y_vals  # (BLOCK_SY,) broadcast scalar + vector

    # Store: out[pid_x, j] = result[j]
    out_ptrs = Out_ptr + pid_x * size_y + offs_y
    tl.store(out_ptrs, result, mask=mask_y)


class ModelNew(torch.nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_x, size_y), dtype=x.dtype, device=x.device)

        BLOCK_SY = triton.next_power_of_2(size_y)

        grid = (size_x,)
        _meshgrid_sin_kernel[grid](x, y, out, size_x, size_y,
                                   BLOCK_SY=BLOCK_SY)
        return out
