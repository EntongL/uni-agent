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

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    mask_i = offs_i < size_x
    mask_j = offs_j < size_y

    # 2D masks
    mask_2d = mask_i[:, None] & mask_j[None, :]

    # 2D index tensors: row_idx[i,j] = offs_i[i], col_idx[i,j] = offs_j[j]
    row_idx = tl.broadcast_to(offs_i[:, None], (BLOCK_I, BLOCK_J))
    col_idx = tl.broadcast_to(offs_j[None, :], (BLOCK_I, BLOCK_J))

    # Load x[row_idx] and y[col_idx] as 2D tensors
    x_2d = tl.load(X_ptr + row_idx, mask=mask_2d, other=0.0)
    y_2d = tl.load(Y_ptr + col_idx, mask=mask_2d, other=0.0)

    result = tl.sin(x_2d) + tl.sin(y_2d)

    out_offs = offs_i[:, None] * size_y + offs_j[None, :]
    tl.store(Out_ptr + out_offs, result, mask=mask_2d)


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
