import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_transpose_kernel(
    x1_ptr, x2_ptr, out_ptr,
    B, dim1, dim2,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    # out shape: [dim1+dim2, B]
    # out[i, j] = x1[j, i] if i < dim1 else x2[j, i - dim1]
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i_off = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    j_off = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    # For each (i, j) in output tile, we need x1[j, i] or x2[j, i-dim1]
    # We handle the two regions separately.
    # Region 1: i < dim1 -> x1[j, i], x1 is [B, dim1], x1[j, i] = x1_ptr[j * dim1 + i]
    # Region 2: i >= dim1 -> x2[j, i-dim1], x2 is [B, dim2], x2[j, i-dim1] = x2_ptr[j * dim2 + (i-dim1)]

    # Mask for valid i, j
    mask_i = i_off < (dim1 + dim2)
    mask_j = j_off < B
    mask2d = mask_i[:, None] & mask_j[None, :]

    # Region 1: i < dim1
    mask_r1 = (i_off < dim1)[:, None] & mask2d
    # x1[j, i] -> x1_ptr[j * dim1 + i], transposed access: i varies along rows, j along cols
    # For tile: out[i, j] = x1[j, i]
    # x1 row index = j, col index = i
    x1_ptrs = x1_ptr + j_off[None, :] * dim1 + i_off[:, None]
    x1_vals = tl.load(x1_ptrs, mask=mask_r1, other=0.0)

    # Region 2: i >= dim1
    mask_r2 = (i_off >= dim1)[:, None] & mask2d
    # out[i, j] = x2[j, i - dim1]
    # x2 row index = j, col index = i - dim1
    x2_ptrs = x2_ptr + j_off[None, :] * dim2 + (i_off - dim1)[:, None]
    x2_vals = tl.load(x2_ptrs, mask=mask_r2, other=0.0)

    result = tl.where((i_off < dim1)[:, None], x1_vals, x2_vals)

    out_ptrs = out_ptr + i_off[:, None] * B + j_off[None, :]
    tl.store(out_ptrs, result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        B = x1.shape[0]
        dim1 = self.dim1
        dim2 = self.dim2
        total_dim = dim1 + dim2
        out = torch.empty((total_dim, B), device=x1.device, dtype=x1.dtype)

        BLOCK_I = 32
        BLOCK_J = 32

        grid = (triton.cdiv(total_dim, BLOCK_I), triton.cdiv(B, BLOCK_J))
        _cat_transpose_kernel[grid](
            x1, x2, out,
            B, dim1, dim2,
            BLOCK_I=BLOCK_I,
            BLOCK_J=BLOCK_J,
        )
        return out
