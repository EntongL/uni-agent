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

    # Load x[offs_i] shape (BLOCK_I,) and y[offs_j] shape (BLOCK_J,)
    x_vals = tl.load(X_ptr + offs_i, mask=mask_i, other=0.0)  # (BLOCK_I,)
    y_vals = tl.load(Y_ptr + offs_j, mask=mask_j, other=0.0)  # (BLOCK_J,)

    # sin(x[i]) shape (BLOCK_I, 1), sin(y[j]) shape (1, BLOCK_J)
    sin_x = tl.sin(x_vals)[:, tl.newaxis]  # (BLOCK_I, 1)
    sin_y = tl.sin(y_vals)[tl.newaxis, :]  # (1, BLOCK_J)

    result = sin_x + sin_y  # (BLOCK_I, BLOCK_J) via broadcasting

    out_ptrs = Out_ptr + offs_i[:, tl.newaxis] * size_y + offs_j[tl.newaxis, :]
    mask_2d = mask_i[:, tl.newaxis] & mask_j[tl.newaxis, :]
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

        BLOCK_I = 16
        BLOCK_J = 64

        grid = (triton.cdiv(size_x, BLOCK_I), triton.cdiv(size_y, BLOCK_J))
        _meshgrid_sin_kernel[grid](x, y, out, size_x, size_y,
                                   BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
