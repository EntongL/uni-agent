import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sin_kernel(x_ptr, y_ptr, out_ptr,
                         size_x, size_y,
                         BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    # Use flat 1D indexing within the block
    flat_idx = tl.arange(0, BLOCK_I * BLOCK_J)
    i_flat = flat_idx // BLOCK_J
    j_flat = flat_idx % BLOCK_J

    i_global = pid_i * BLOCK_I + i_flat
    j_global = pid_j * BLOCK_J + j_flat

    i_valid = i_global < size_x
    j_valid = j_global < size_y
    valid = i_valid & j_valid

    x_vals = tl.load(x_ptr + i_global, mask=i_valid, other=0.0)
    y_vals = tl.load(y_ptr + j_global, mask=j_valid, other=0.0)

    result_1d = tl.sin(x_vals) + tl.sin(y_vals)

    out_row = pid_i * BLOCK_I + i_flat
    out_col = pid_j * BLOCK_J + j_flat
    out_linear = out_row * size_y + out_col

    tl.store(out_ptr + out_linear, result_1d, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_x, size_y), dtype=x.dtype, device=x.device)

        BLOCK_I = 16
        BLOCK_J = 64

        grid = (triton.cdiv(size_x, BLOCK_I), triton.cdiv(size_y, BLOCK_J))
        _meshgrid_sin_kernel[grid](x, y, out, size_x, size_y,
                                   BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
