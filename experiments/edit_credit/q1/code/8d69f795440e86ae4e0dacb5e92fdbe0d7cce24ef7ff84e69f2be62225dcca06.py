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

    i_offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    j_offs = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    i_mask = i_offs < size_x
    j_mask = j_offs < size_y

    # Load x[i] for each row i (shape BLOCK_I)
    x_vals = tl.load(x_ptr + i_offs, mask=i_mask, other=0.0)  # (BLOCK_I,)
    # Load y[j] for each col j (shape BLOCK_J)
    y_vals = tl.load(y_ptr + j_offs, mask=j_mask, other=0.0)  # (BLOCK_J,)

    # sin(x[i]) shape (BLOCK_I, 1), sin(y[j]) shape (1, BLOCK_J)
    sin_x = tl.sin(x_vals)[:, tl.newaxis]  # (BLOCK_I, 1)
    sin_y = tl.sin(y_vals)[tl.newaxis, :]  # (1, BLOCK_J)

    result = sin_x + sin_y  # (BLOCK_I, BLOCK_J) via broadcasting

    out_offs = i_offs[:, tl.newaxis] * size_y + j_offs[tl.newaxis, :]
    out_mask = i_mask[:, tl.newaxis] & j_mask[tl.newaxis, :]
    tl.store(out_ptr + out_offs, result, mask=out_mask)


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
