import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_transpose_kernel(x1, x2, out, dim1, dim2, batch_size, BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i_off = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    j_off = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    i_mask = i_off < (dim1 + dim2)
    j_mask = j_off < batch_size

    # For i < dim1: read from x1[j, i]
    # For i >= dim1: read from x2[j, i - dim1]
    # x1 is (batch_size, dim1), so x1[j, i] is at x1 + j * dim1 + i
    # x2 is (batch_size, dim2), so x2[j, i-dim1] is at x2 + j * dim2 + (i - dim1)

    # Load from x1: shape (BLOCK_J, BLOCK_I) -> x1[j_off[:,None], i_off[None,:]]
    x1_ptrs = x1 + j_off[:, None] * dim1 + i_off[None, :]
    x1_mask = (i_off[None, :] < dim1) & j_mask[:, None]
    x1_val = tl.load(x1_ptrs, mask=x1_mask, other=0.0)

    # Load from x2: shape (BLOCK_J, BLOCK_I) -> x2[j_off[:,None], (i_off-dim1)[None,:]]
    x2_ptrs = x2 + j_off[:, None] * dim2 + (i_off - dim1)[None, :]
    x2_mask = (i_off[None, :] >= dim1) & j_mask[:, None]
    x2_val = tl.load(x2_ptrs, mask=x2_mask, other=0.0)

    # Combine: where i < dim1 use x1_val, else use x2_val
    # x1_val is (BLOCK_J, BLOCK_I), we need output (BLOCK_I, BLOCK_J)
    result = tl.where((i_off[None, :] < dim1), x1_val, x2_val)
    # Transpose to get (BLOCK_I, BLOCK_J)
    result = tl.trans(result)

    out_ptrs = out + i_off[:, None] * batch_size + j_off[None, :]
    out_mask = i_mask[:, None] & j_mask[None, :]
    tl.store(out_ptrs, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        dim1 = self.dim1
        dim2 = self.dim2
        batch_size = x1.shape[0]
        out = torch.empty((dim1 + dim2, batch_size), device=x1.device, dtype=x1.dtype)

        BLOCK_I = 32
        BLOCK_J = 32
        grid = ((dim1 + dim2 + BLOCK_I - 1) // BLOCK_I, (batch_size + BLOCK_J - 1) // BLOCK_J)

        _cat_transpose_kernel[grid](x1, x2, out, dim1, dim2, batch_size, BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
