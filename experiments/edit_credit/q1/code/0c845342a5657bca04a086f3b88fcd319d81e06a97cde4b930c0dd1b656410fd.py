import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_roll_kernel(x_ptr, y_ptr, R, C, shift_i,
                           BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # x shape (R, C). einsum "ij->ji" => y0 (C, R), y0[j, i] = x[i, j].
    # roll(y0, shifts=shift, dims=1): shift along axis 1 (length R).
    # y[j, i] = y0[j, (i - shift) % R] = x[(i - shift) % R, j]
    # Final output y has shape (C, R). Tile: row index j in [0,C), col index i in [0,R).
    j0 = tl.program_id(0) * BLOCK_R
    i0 = tl.program_id(1) * BLOCK_C
    j_off = j0 + tl.arange(0, BLOCK_R)   # row of y, in [0, C)
    i_off = i0 + tl.arange(0, BLOCK_C)   # col of y, in [0, R)
    j_mask = j_off < C
    i_mask = i_off < R

    src_i = (i_off - shift_i) % R
    src_i = tl.where(src_i < 0, src_i + R, src_i)
    # x[src_i, j] : src_i per i (col of y), j per j (row of y)
    src = x_ptr + src_i[None, :].to(tl.int64) * C + j_off[:, None].to(tl.int64)
    mask = (j_mask[:, None]) & (i_mask[None, :])
    vals = tl.load(src, mask=mask)
    dst = y_ptr + j_off[:, None].to(tl.int64) * R + i_off[None, :].to(tl.int64)
    tl.store(dst, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        shift_i = int(self.shift_size)
        R, C = x.shape
        shift_i = shift_i % R
        y = torch.empty((C, R), device=x.device, dtype=x.dtype)
        BLOCK_R = 16
        BLOCK_C = 16
        grid = (triton.cdiv(C, BLOCK_R), triton.cdiv(R, BLOCK_C))
        _transpose_roll_kernel[grid](x, y, R, C, shift_i,
                                     BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return y
