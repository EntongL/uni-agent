import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sin_kernel(X_ptr, Y_ptr, Out_ptr,
                         size_x, size_y,
                         BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i_start = pid_i * BLOCK_I
    j_start = pid_j * BLOCK_J

    # 1D index vectors
    i_idx = i_start + tl.arange(0, BLOCK_I)  # [BLOCK_I]
    j_idx = j_start + tl.arange(0, BLOCK_J)  # [BLOCK_J]

    # Create 2D index tensors via broadcasting with zeros
    # i_2d has shape [BLOCK_I, BLOCK_J], each row i is i_idx[i]
    i_2d = tl.broadcast_to(tl.reshape(i_idx, (BLOCK_I, 1)), (BLOCK_I, BLOCK_J))
    # j_2d has shape [BLOCK_I, BLOCK_J], each col j is j_idx[j]
    j_2d = tl.broadcast_to(tl.reshape(j_idx, (1, BLOCK_J)), (BLOCK_I, BLOCK_J))

    mask_i = i_2d < size_x
    mask_j = j_2d < size_y
    mask_2d = mask_i & mask_j

    # Load x[i] and y[j] broadcast to 2D
    x_2d = tl.load(X_ptr + i_2d, mask=mask_2d, other=0.0)
    y_2d = tl.load(Y_ptr + j_2d, mask=mask_2d, other=0.0)

    res = tl.sin(x_2d) + tl.sin(y_2d)

    out_linear = i_2d * size_y + j_2d
    tl.store(Out_ptr + out_linear, res, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_x, size_y), device=x.device, dtype=x.dtype)

        BLOCK_I = 16
        BLOCK_J = 64

        grid = (triton.cdiv(size_x, BLOCK_I), triton.cdiv(size_y, BLOCK_J))
        _meshgrid_sin_kernel[grid](x, y, out, size_x, size_y,
                                   BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
