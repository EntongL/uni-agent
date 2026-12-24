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

    # Build 2D index masks
    # i_2d shape (BLOCK_I, 1), j_2d shape (1, BLOCK_J)
    # We need to load x[i] for each row and y[j] for each col
    # Load x values: for each i in BLOCK_I, load x[i] -> shape (BLOCK_I,)
    # Load y values: for each j in BLOCK_J, load y[j] -> shape (BLOCK_J,)
    # Then broadcast to (BLOCK_I, BLOCK_J)

    # Use 2D loading: x_idx[i, j] = i_offs[i] for all j
    # y_idx[i, j] = j_offs[j] for all i
    # Create 2D index tensors
    i_2d = i_offs  # (BLOCK_I,)
    j_2d = j_offs  # (BLOCK_J,)

    # Load x as 1D (BLOCK_I,), y as 1D (BLOCK_J,)
    x_1d = tl.load(x_ptr + i_offs, mask=i_mask, other=0.0)  # (BLOCK_I,)
    y_1d = tl.load(y_ptr + j_offs, mask=j_mask, other=0.0)  # (BLOCK_J,)

    # Reshape to 2D for broadcasting: (BLOCK_I, 1) and (1, BLOCK_J)
    sin_x = tl.sin(tl.reshape(x_1d, (BLOCK_I, 1)))  # (BLOCK_I, 1)
    sin_y = tl.sin(tl.reshape(y_1d, (1, BLOCK_J)))  # (1, BLOCK_J)

    # Broadcast add: (BLOCK_I, BLOCK_J)
    result = sin_x + sin_y

    # Output offsets: (BLOCK_I, BLOCK_J)
    out_offs = tl.reshape(i_offs, (BLOCK_I, 1)) * size_y + tl.reshape(j_offs, (1, BLOCK_J))
    out_mask = tl.reshape(i_mask, (BLOCK_I, 1)) & tl.reshape(j_mask, (1, BLOCK_J))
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
