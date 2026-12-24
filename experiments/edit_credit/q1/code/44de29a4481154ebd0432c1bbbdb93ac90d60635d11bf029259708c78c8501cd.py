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

    i_offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    j_offs = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    i_mask = i_offs < size_x
    j_mask = j_offs < size_y

    # load x[i] for each i in this tile (shape [BLOCK_I])
    x_vals = tl.load(X_ptr + i_offs, mask=i_mask, other=0.0)
    # load y[j] for each j in this tile (shape [BLOCK_J])
    y_vals = tl.load(Y_ptr + j_offs, mask=j_mask, other=0.0)

    sin_x = tl.sin(x_vals)  # [BLOCK_I]
    sin_y = tl.sin(y_vals)  # [BLOCK_J]

    # broadcast: result[i, j] = sin_x[i] + sin_y[j]
    res = sin_x[:, None] + sin_y[None, :]  # [BLOCK_I, BLOCK_J]

    out_ptrs = Out_ptr + i_offs[:, None] * size_y + j_offs[None, :]
    tl.store(out_ptrs, res, mask=i_mask[:, None] & j_mask[None, :])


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
