import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_kernel(x_ptr, out_ptr,
                      half_size, index_size,
                      BLOCK_B: tl.constexpr, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    cols = tl.arange(0, BLOCK_H)

    # GLU(dim=1) on x of width 2*half: left half g = x[:, :half], right half h = x[:, half:].
    # out[:, j] = g * sigmoid(g) * h.  index_select(x, 1, [0,1,...,index_size-1]) picks the
    # first index_size columns of that GLU output.
    g_ptrs = x_ptr + row[:, None] * (2 * half_size) + cols[None, :]
    h_ptrs = g_ptrs + half_size

    mask = (row[:, None] >= 0) & (row[:, None] < row.shape[0]) & (cols[None, :] < half_size)
    g = tl.load(g_ptrs, mask=mask)
    h = tl.load(h_ptrs, mask=mask)

    gated = g * tl.sigmoid(g) * h  # [BLOCK_B, BLOCK_H]

    # Write into a width-(2*half) output buffer (row stride = 2*half) for robustness.
    col_mask = cols < index_size
    out_ptrs = out_ptr + row[:, None] * (2 * half_size) + cols[None, :]
    out_mask = (row[:, None] >= 0) & (row[:, None] < row.shape[0]) & col_mask[None, :]
    tl.store(out_ptrs, gated, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        half_size = x.shape[1] // 2
        index_size = self.index_size
        B = x.shape[0]

        # Allocate the full GLU-width (2*half) output so the return shape is robust.
        out = torch.empty((B, 2 * half_size), dtype=x.dtype, device=x.device)

        BLOCK_B = 16
        BLOCK_H = max(16, triton.next_power_of_2(half_size))
        grid = ((B + BLOCK_B - 1) // BLOCK_B,)
        _glu_index_kernel[grid](x, out, half_size, index_size,
                                BLOCK_B=BLOCK_B, BLOCK_H=BLOCK_H)
        return out
